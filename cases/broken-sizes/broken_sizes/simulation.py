"""The case's simulation door (spec §0/6, §0/7, §0/17, §0/23): the v4 engine, the transfer hook, the fixed
RPT and price schedule, the run cache.

    lum = run(lumoda_name(p), p, parameters={})                                    # the path's Lumoda
    sc  = schedule(lum)                                                            # the same goods (R6, R23)
    with decision_database(lum, p) as (con, identity):                             # the plan's input (R7)
        g = source.decision_input(con, "AW24")
    k   = run("rule_AW24", p, plan=transfer_plan(plan, w), schedule=sc,
              decision_day=decision_day("AW24"), parameters={"season": "AW24", "arm": "rule"})   # RunRecord

This module is on the measurement side (`tests/test_leak.py` `SIMULATION_MODULES`): it runs Initial
allocation's English engine (`initial_allocation.engine`, the door to the generator). The decision modules do
not import it; an arm produces only a `broken_sizes.plan.Plan`, and this module turns the plan into engine
rows and puts it into the hook.

**Run** (`run`). Initial allocation's `engine.run` does not open the `manual_transfer` hook; the case takes
the same steps with the engine's parts and its own hooks:

    plan None     a Lumoda run: no hook injected, the three recorders (`engine.RECORDED`) wrap Lumoda
                  (`meta["types"] == {}`)
    plan given    manual_transfer     BrokenTransfer(Lumoda's manual transfer, plan, decision_day); not
                                      recorded, because the transfers show in the `shipment` table
                                      (`type == "manual_transfer"`)
                  rpt                 engine.Recorder(ScheduledRPT(Lumoda's RPT, schedule, every option))
                  markdown            engine.Recorder(ScheduledMarkdown(Lumoda's markdown, schedule, every option))
                  initial_allocation  engine.Recorder(Lumoda's initial allocation); the other hooks Lumoda's

So up to the decision day every arm's world is exactly the path's Lumoda run; on the decision day the plan
comes in through the hook; the RPT orders and the price decisions replay the Lumoda run's record
(`logs["rpt"]` and `logs["markdown"]` equal Lumoda's, tested) and the only difference between the arms is the
transfer. Replenishment and Lumoda's area managers' transfers stay reactive.

In a plan run `parameters` carries exactly `season` (a test season) and `arm` (no other key besides
`path`), equal to the plan's (`TransferPlan.season`, `.arm`); in a Lumoda run only `path` may be given.
`decision_day` must be that season's decision day index (`decision_day(season)`). A change in the decision
code (rule, model, forecast, eligibility) enters the key **through the plan's identity**
(`BrokenTransfer.parameters()`); so those modules' bytes are not in the key.

**Cache** under `cache` (default `output/runs/`) as `<name>_<key[:20]>`, with the engine's writer and readers.
A `cache` pointing at Initial allocation's output folder (`cases/initial-allocation/output/`) is rejected.

**Key** (`prepare`). `engine.key_content`: name, `parameters` (the caller's + `path`), the type and
`policy_identity` of the injected hooks (in the transfer hook the identity of the plan and the decision day,
`base`'s type; in the RPT and markdown hooks the schedule's content identity and options), seeds, scale,
number of days, Initial allocation's code digest, the v4 fingerprint, library versions. `content["case"] =
case_code_digest()`: this package's code that affects the simulation (`SIMULATION_MODULES`; line ends LF).
The other modules (`RUN_EXCLUDED`) do not enter the key.

**Paths.** The demand seed is Initial allocation's `game.demand_seed(path)` (path 0 the published world,
`None`). On path p > 0 the plan's input is the published form of that path's Lumoda run
(`decision_database`).
"""

import contextlib
import gc
import hashlib
import json
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from initial_allocation import engine
from initial_allocation import game as ia_game
from initial_allocation.policy import ScheduledMarkdown, ScheduledRPT
from perakende_veri.v4 import sabitler as _v4_constants

from broken_sizes import constants, source
from broken_sizes.plan import Plan, sort_moves
from broken_sizes.policy import BrokenTransfer, TransferPlan

PACKAGE_ROOT = Path(__file__).resolve().parent
RUN_DIR = PACKAGE_ROOT.parent / "output" / "runs"
# The key's case code: the modules that change the simulated tables. The decision modules are not here: a
# decision change enters the key through the plan's identity. Every module of the package is in exactly one
# of the two lists (tests/test_leak.py).
SIMULATION_MODULES = ("__init__", "policy", "simulation")
RUN_EXCLUDED = ("constants", "ordering", "source", "measures", "eligibility", "forecast", "rule", "model",
                "plan", "referee", "metrics", "game", "story")
MANUAL_TRANSFER = "manual_transfer"      # the engine hook the plan enters (`engine.HOOKS`)
# The generator's day axis the measurement needs (only this door and `referee` reach the generator):
# the first day of the warm-up (day 0) and the last day of the published window
WARMUP_START = _v4_constants.ISINMA_BASLANGIC
WINDOW_END = _v4_constants.BITIS


# ---------------------------------------------------------------------------
# Code digest
# ---------------------------------------------------------------------------


def case_code_files(root: Path | None = None) -> dict[str, Path]:
    """`broken_sizes/<m>.py` (SIMULATION_MODULES) and the closure of the shared modules they import
    (`shared/<m>.py`; `engine.shared_closure`, no seed)."""
    root = PACKAGE_ROOT if root is None else Path(root)
    case = {f"broken_sizes/{m}.py": root / f"{m}.py" for m in sorted(SIMULATION_MODULES)}
    shared_root = Path(engine.CODE_ROOTS["shared"])
    shared = {f"shared/{m}.py": shared_root / f"{m}.py"
              for m in engine.shared_closure(list(case.values()), shared_root, seed=())}
    return dict(sorted({**case, **shared}.items()))


def case_code_digest(root: Path | None = None) -> str:
    """The relative path + content sha256 of `case_code_files` (line ends LF). `root`: the package folder
    (for tests)."""
    digest = hashlib.sha256()
    for name, path in case_code_files(root).items():
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Decision day and plan
# ---------------------------------------------------------------------------


def _check_season(season) -> str:
    if season not in constants.TEST_SEASONS:
        raise ValueError(f"not a test season: {season!r} (valid: {constants.TEST_SEASONS})")
    return season


def decision_day(season: str) -> int:
    """The season's decision day index in the v4 world (`constants.day_index`; `constants.DECISION`); a
    season outside the test seasons `ValueError`."""
    return constants.day_index(constants.DECISION[_check_season(season)])


def transfer_plan(plan: Plan, w) -> TransferPlan:
    """Turns `Plan.moves` into the world's row indexes: donor → `source`, receiver → `destination` (`w.stores`
    row index), product_id → `sku` (`w.products` row index), `units`; identity, season and arm the plan's.
    The rows are in the order of the plan's identity (`plan.ORDER`: option_id, receiver, donor, size_order,
    canonical): the same plan, whatever its input order, gives the same run (the engine takes a source's
    rows in turn). A store or product not in the world `ValueError`."""
    h = sort_moves(plan.moves)
    st = pd.Index(w.stores["store_id"].astype(str))
    pr = pd.Index(w.products["product_id"].astype(str))
    if st.has_duplicates or pr.has_duplicates:
        raise ValueError("the world has duplicate store_id or product_id values")
    source_ = st.get_indexer(h["donor"].astype(str))
    destination = st.get_indexer(h["receiver"].astype(str))
    sku = pr.get_indexer(h["product_id"].astype(str))
    for name, index, ids in (("donor", source_, h["donor"]), ("receiver", destination, h["receiver"]),
                             ("product_id", sku, h["product_id"])):
        if (index < 0).any():
            missing = sorted(set(ids.astype(str)[index < 0]))[:5]
            raise ValueError(f"plan `{name}` not in the world: {missing}")
    return TransferPlan(source=source_, destination=destination, sku=sku, units=h["units"].to_numpy(dtype=np.int64),
                        identity=plan.identity, season=plan.season, arm=plan.arm)


# ---------------------------------------------------------------------------
# Preparation and key
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Prepared:
    """A run's fixed inputs and key (without running; `prepare`)."""

    name: str
    scale: str
    path: int
    demand_seed: int | None
    n_days: int | None
    policies: dict          # hook → injected policy (the transfer hook, the RPT and markdown schedule recorders)
    content: dict
    key: str


def lumoda_name(path: int = 0) -> str:
    """The name of the path's Lumoda run: path 0 `lumoda`, path p `p<p>_lumoda`."""
    return "lumoda" if int(path) == 0 else f"p{int(path)}_lumoda"


def _check_plan(plan: TransferPlan, sc: engine.Schedule | None, decision: int | None, parameters: dict,
                w, n_days: int | None) -> None:
    if sc is None:
        raise ValueError("a plan run needs the schedule (R6, R23): schedule=schedule(lumoda_run)")
    if decision is None:
        raise ValueError("a plan run needs decision_day: decision_day=decision_day(season)")
    extra = set(parameters) - {"path", "season", "arm"}
    if extra:
        raise ValueError(f"a plan run's parameters carry only season, arm (and path); extra: {sorted(extra)}")
    season = parameters.get("season")
    if season not in constants.TEST_SEASONS:
        raise ValueError(f"a plan run's `parameters['season']` must be one of {constants.TEST_SEASONS}: {season!r}")
    arm = parameters.get("arm")
    if not isinstance(arm, str) or not arm:
        raise ValueError(f"a plan run needs `parameters['arm']` (the arm's name): {arm!r}")
    for name in ("season", "arm"):
        if getattr(plan, name) != parameters[name]:
            raise ValueError(f"the plan's {name} is {getattr(plan, name)!r}, the run's parameters['{name}'] "
                             f"{parameters[name]!r}")
    if int(decision) != decision_day(season):
        raise ValueError(f"decision_day {decision} must equal the {season} decision day ({decision_day(season)})")
    if n_days is not None and int(n_days) <= int(decision):
        raise ValueError(f"n_days {n_days} does not reach the decision day ({decision}): the plan never applies")
    O = len(w.options)
    if int(sc.option_count) != O:
        raise ValueError(f"the schedule's option count {sc.option_count} ≠ the world's {O}")
    for name, upper in (("source", len(w.stores)), ("destination", len(w.stores)), ("sku", len(w.products))):
        a = getattr(plan, name)
        if len(a) and (int(a.min()) < 0 or int(a.max()) >= upper):
            raise ValueError(f"plan `{name}` outside the world: [{int(a.min())}, {int(a.max())}] ∉ [0, {upper})")
    if len(plan) and int(plan.units.min()) <= 0:
        raise ValueError("the plan's units must be positive")


def prepare(name: str, path: int = 0, scale: str = "full", *, plan: TransferPlan | None = None,
            schedule: engine.Schedule | None = None, decision_day: int | None = None, parameters: dict,
            n_days: int | None = None) -> Prepared:
    """The policies and the key content, without running (module note)."""
    if not engine._NAME_PATTERN.match(name):
        raise ValueError(f"the run name must fit a file name: {name!r}")
    scale = str(scale).lower()
    if scale not in engine.SCALES:
        raise ValueError(f"the scale must be one of {sorted(engine.SCALES)}: {scale!r}")
    path = int(path)
    if "path" in parameters and int(parameters["path"]) != path:
        raise ValueError(f"parameters['path'] ({parameters['path']}) contradicts path={path}")
    if plan is None and (schedule is not None or decision_day is not None):
        raise ValueError("a Lumoda run (no plan) takes neither schedule nor decision_day")
    if plan is None and not set(parameters) <= {"path"}:
        raise ValueError(f"a Lumoda run's parameters carry only path: {sorted(parameters)}")
    w = engine.world(scale)
    given = {}
    if plan is not None:
        _check_plan(plan, schedule, decision_day, parameters, w, n_days)
        O = len(w.options)
        given[MANUAL_TRANSFER] = BrokenTransfer(engine.lumoda(MANUAL_TRANSFER), plan, decision_day)
        given["rpt"] = engine.Recorder(ScheduledRPT(engine.lumoda("rpt"), schedule, np.arange(O)))
        given["markdown"] = engine.Recorder(ScheduledMarkdown(engine.lumoda("markdown"), schedule, np.arange(O)))
    types = {a: engine._type_name(p) for a, p in given.items()}
    identities = {a: k for a, p in given.items() if (k := engine.policy_identity(p))}
    seed = ia_game.demand_seed(path)
    content = engine.key_content(name=name, parameters={**parameters, "path": path}, demand_seed=seed,
                                 operations_seed=engine.SEED, scale=scale, n_days=n_days,
                                 types=types, policies=identities)
    content["case"] = case_code_digest()
    return Prepared(name=name, scale=scale, path=path, demand_seed=seed, n_days=n_days,
                    policies=given, content=content, key=engine._digest(content))


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


def _writable(cache: Path) -> Path:
    cache = Path(cache)
    forbidden = engine.RUN_DIR.resolve().parent                    # cases/initial-allocation/output
    if cache.resolve().is_relative_to(forbidden):
        raise ValueError(f"Initial allocation's cache is read-only: {cache}")
    return cache


def run(name: str, path: int = 0, scale: str = "full", *, plan: TransferPlan | None = None,
        schedule: engine.Schedule | None = None, decision_day: int | None = None, parameters: dict,
        cache: Path | None = RUN_DIR, n_days: int | None = None, lazy: bool = True):
    """A run (module note); read from the cache without running if it is there. Returns an
    `engine.RunRecord` (`lazy`) or an `engine.Run`. `plan` None: a Lumoda run. `cache=None` turns the cache off
    (it cannot be lazy). `n_days` is for tests."""
    if cache is not None:
        cache = _writable(cache)
    if lazy and cache is None:
        raise ValueError("a lazy run record needs the cache (cache=None given)")
    h = prepare(name, path, scale, plan=plan, schedule=schedule, decision_day=decision_day, parameters=parameters,
                n_days=n_days)
    if cache is not None:
        engine._delete_leftovers(cache)
        k = (engine._read_lazy if lazy else engine._read)(engine._folder(cache, name, h.key), h.key)
        if k is not None:
            return k

    t0 = time.perf_counter()
    w = engine.world(h.scale)
    policies = {**{a: engine.Recorder(engine.lumoda(a)) for a in engine.RECORDED if a not in h.policies},
                **h.policies}
    hooks = {engine.HOOKS[a]: engine._Hook(p, w) for a, p in policies.items()}
    raw = engine._v4_simulate(w.native, engine._V4Policies(**hooks), gun_sayisi=h.n_days,
                              operasyon_tohumu=engine.SEED, kayit_talep=True, talep_tohumu=h.demand_seed,
                              gecmis_kaydi=False)
    t1 = time.perf_counter()
    truth = engine.truth_table(w, raw)
    del raw[engine._RAW_DEMAND]
    tables = engine._english_tables(engine._v4_tables.hareket_tablolari(w.native, raw))
    del raw
    logs = {a: pd.DataFrame(policies[a].log_table()).reset_index(drop=True)
            for a in engine.HOOK_NAMES if callable(getattr(policies.get(a), "log_table", None))}
    meta = {
        "key": h.key,
        **h.content,
        "engine_seconds": round(t1 - t0, 1),
        "total_seconds": round(time.perf_counter() - t0, 1),
        "peak_memory_gb": engine._peak_memory_gb(),
        "tables": sorted(tables),
        "logs": sorted(logs),
        "row_counts": {a: len(d) for a, d in sorted(tables.items())} | {engine.TRUTH: len(truth)},
        "truth_totals": {s: int(truth[s].to_numpy().sum(dtype=np.int64)) for s in engine.TRUTH_COLUMNS},
    }
    r = engine.Run(tables=tables, truth=truth, meta=meta, logs=logs)
    if cache is None:
        return engine._round_trip(r)
    folder = engine._folder(cache, name, h.key)
    engine._write(folder, r)
    del r, tables, truth
    if lazy:
        k = engine._read_lazy(folder, h.key)
        if k is None:
            raise RuntimeError(f"the run was written but cannot be read: {folder}")
        k.from_cache = False
        return k
    return engine._read_written(folder, h.key)


def in_cache(h: Prepared, cache: Path = RUN_DIR) -> bool:
    """Is the run complete in `cache` with a matching key (without reading or deleting)?"""
    meta = engine._folder(Path(cache), h.name, h.key) / "meta.json"
    try:
        return json.loads(meta.read_text(encoding="utf-8")).get("key") == h.key
    except (FileNotFoundError, ValueError):
        return False


# ---------------------------------------------------------------------------
# What a Lumoda run gives
# ---------------------------------------------------------------------------


def _is_lumoda(r) -> None:
    if r.meta.get("types") != {}:
        raise ValueError(f"a Lumoda run was expected (no injected hook); the run's hooks: "
                         f"{sorted(r.meta.get('types') or {})}")


def schedule(lumoda_run) -> engine.Schedule:
    """A frozen `engine.Schedule` from the path's Lumoda run's recorded RPT and markdown decisions (R6, R23;
    its identity from its content enters the plan run's key). `ValueError` if not a Lumoda run."""
    _is_lumoda(lumoda_run)
    return engine.schedule(lumoda_run).freeze()


def published(r) -> dict[str, pd.DataFrame]:
    """The run's published form (`engine.published_form`: the clean tables + the dirty records of publishing;
    18 tables). On path p > 0 it is the plan's input (R7)."""
    return engine.published_form({a: r.table(a) for a in r.meta["tables"]}, r.meta["scale"])


@contextlib.contextmanager
def decision_database(lumoda_run, path: int) -> Iterator[tuple[duckdb.DuckDBPyConnection, str | None]]:
    """A DuckDB connection for the plan's input and the learning cache's source identity (R7):

        with decision_database(lum, p) as (con, identity):
            g = source.decision_input(con, season); lt = forecast.learnt(con, season, cache, source_identity=identity)

    Path 0: a read-only connection to the published English v4 file (`source.connect()`), identity `None`
    (learning finds the file's identity itself); `lumoda_run` is not read, and if given it must be path 0's
    Lumoda run (`None` is accepted too). Path p > 0: the published form of the path's Lumoda run
    (`published`, 18 tables) is written table by table into a temporary DuckDB file under `%TEMP%` (each
    DataFrame released once written), the identity is the Lumoda run's key; on exit the connection closes and
    the file is deleted."""
    path = int(path)
    if lumoda_run is not None or path != 0:
        _is_lumoda(lumoda_run)
        run_path = int(lumoda_run.meta["parameters"]["path"])
        if run_path != path:
            raise ValueError(f"the Lumoda run is path {run_path}'s, path {path} was asked for")
    if path == 0:
        con = source.connect()
        try:
            yield con, None
        finally:
            con.close()
        return
    with tempfile.TemporaryDirectory(prefix="broken_sizes_path_") as folder:
        t = published(lumoda_run)
        con = duckdb.connect(str(Path(folder) / f"p{path}_published.duckdb"))
        try:
            for name in sorted(t):
                con.register("_table", t.pop(name))
                con.execute(f"create table {name} as select * from _table")
                con.unregister("_table")
                gc.collect()
            del t
            yield con, lumoda_run.meta["key"]
        finally:
            con.close()
