"""The case's simulation door (spec §0/11, §0/13, §4.1): the v4 engine, the arms, the RPT schedule, the
run cache.

    lum = run(lumoda_name(p), None, path=p, parameters={}, rpt_schedule=None)       # the path's Lumoda
    sc  = rpt_schedule(lum)                                                         # the same goods (R4)
    k   = run("opt_SS25", lambda base: Optimisation(base, idx, learnt, "free", "promotion"),
              path=p, parameters={"season": "SS25"}, rpt_schedule=sc)               # RunRecord
    published(lum)                                                                  # the path's learning input

This module is on the measurement side (`tests/test_leak.py` `MEASURE_MODULES`): it runs Initial
allocation's English engine (`initial_allocation.engine`, the only door to the generator) and touches the
hidden truth (the `truth` table). The decision modules do not import it; `build_arm` builds the arm
object and the arm reads only the `View`.

**Run** (`run`). The engine's `run` (`engine.run`) with the case's hooks:

    markdown            build_arm(base), base = engine.lumoda("markdown") (the arm hands the others to
                        Lumoda); if build_arm is None, Lumoda's recorded decision (the engine's Recorder)
    rpt                 with rpt_schedule, engine.Recorder(ScheduledRPT(engine.lumoda("rpt"), schedule,
                        options = every option)) (Ruling R4: the same path's Lumoda RPT is replayed);
                        if None, Lumoda's recorded RPT
    initial_allocation  Lumoda's recorded decision; the other hooks Lumoda's (not recorded)
    the engine: demand recorded, demand_seed = demand_seed(path), operations_seed = engine.SEED, no
    history record (R12: the arm keeps its own rate history); truth = engine.truth_table, the tables
    relabelled into English

In a decision arm (`build_arm` given) `rpt_schedule` is required and `parameters["season"]` is the run's
single test season (Ruling R5): the arm's `test_idx` must be exactly that season's Collection options.
The arm `build_arm(base)` returns must carry the given Lumoda rule as its `base` (its identity enters the
key through it). The logs `logs[hook]`: `markdown` the arm's `log_table()` (in a Lumoda run the
recorder's [O, 3] log); `rpt` the RPT recorder's log (in a scheduled run the orders the schedule
replays, that is the same as the Lumoda run's RPT log; tested); `initial_allocation` Lumoda's.

**Cache** under `cache` (default `output/runs/`) as `<name>_<key[:20]>`, the engine's writer and reader.
A `cache` pointing at Initial allocation's output folder (`cases/initial-allocation/output/`) is
rejected.

**Key** (`prepare`). `engine.key_content`: name, `parameters` (the caller's + `path` + `case`), the type
and `policy_identity` of the injected hooks (the arm's `parameters()`: arm, window, floor, test options,
mode, ε source, α, the learnt content identity, the oracle input's identity; the `base` chain
recursively; in the RPT hook the schedule's content identity and options), seeds, scale, number of days,
the engine's code digest, the v4 fingerprint, library versions. `parameters["case"] =
case_code_digest()`: this package's code that affects the simulation (`SIMULATION_MODULES` and their
shared-package closure; line ends LF). The Turkish edition keeps this digest beside the parameters
(`vaka`); here it rides in them so that `engine.run` itself computes the key. Measurement code
(`RUN_EXCLUDED`: referee, metrics, game, story) does not enter the key; the referee builds the oracle
input but the input's content is in the arm's identity.

**Paths.** The demand seed is Initial allocation's `game.demand_seed(path)` (path 0 the published world,
`None`).
"""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from initial_allocation import engine
from initial_allocation import game as ia_game
from initial_allocation.policy import ScheduledRPT

from markdown_calendar import constants, source

PACKAGE_ROOT = Path(__file__).resolve().parent
RUN_DIR = PACKAGE_ROOT.parent / "output" / "runs"
# The case code of the key: the modules that change the simulated tables (this module's in-package
# import closure and the arms' closure; tested). Every module of the package is in exactly one of the two
# lists, except `policy_ablation` (Ruling R24; tested).
SIMULATION_MODULES = ("__init__", "constants", "source", "learning", "forecast", "model", "policy",
                      "ordering", "simulation")
RUN_EXCLUDED = ("referee", "metrics", "game", "story")
SEASONS = constants.TEST_SEASONS + constants.CALIBRATION_SEASONS
CASE = "case"                 # the `parameters` key of the case code digest


# ---------------------------------------------------------------------------
# Code digest
# ---------------------------------------------------------------------------


def case_code_files(root: Path | None = None) -> dict[str, Path]:
    """`markdown_calendar/<m>.py` (SIMULATION_MODULES) and the closure of the shared modules they import
    (`shared/<m>.py`; `engine.shared_closure`, no seed)."""
    root = PACKAGE_ROOT if root is None else Path(root)
    case = {f"markdown_calendar/{m}.py": root / f"{m}.py" for m in sorted(SIMULATION_MODULES)}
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
    policies: dict            # hook → injected policy (the arm, the RPT schedule recorder)
    parameters: dict          # the run's `parameters` (the caller's + path + case)
    content: dict
    key: str


def lumoda_name(path: int = 0) -> str:
    """The name of the path's Lumoda run: path 0 `lumoda`, path p `p<p>_lumoda`."""
    return "lumoda" if int(path) == 0 else f"p{int(path)}_lumoda"


def _build_arm(build_arm: Callable, w, season) -> object:
    if season not in SEASONS:
        raise ValueError(f"a decision arm's `parameters['season']` must be one of {SEASONS}: {season!r}")
    base = engine.lumoda("markdown")
    arm = build_arm(base)
    if getattr(arm, "base", None) is not base:
        raise ValueError("build_arm(base) must carry the given Lumoda rule as `base`")
    expected = source.season_options(w.options, season)
    idx = np.unique(np.asarray(getattr(arm, "test_idx", []), dtype=np.int64))
    if not np.array_equal(idx, expected):
        raise ValueError(f"the arm's test options must be exactly the {season} Collection options "
                         f"(Ruling R5: one test season per run; {len(idx)} ≠ {len(expected)})")
    return arm


def prepare(name: str, build_arm: Callable | None, path: int = 0, scale: str = "full", *, parameters: dict,
            rpt_schedule: engine.Schedule | None, n_days: int | None = None) -> Prepared:
    """The policies and the key content, without running (module note)."""
    if not engine._NAME_PATTERN.match(name):
        raise ValueError(f"the run name must fit a file name: {name!r}")
    scale = str(scale).lower()
    if scale not in engine.SCALES:
        raise ValueError(f"the scale must be one of {sorted(engine.SCALES)}: {scale!r}")
    if build_arm is not None and rpt_schedule is None:
        raise ValueError("a decision arm needs the RPT schedule (Ruling R4): rpt_schedule=rpt_schedule(lumoda_run)")
    path = int(path)
    if "path" in parameters and int(parameters["path"]) != path:
        raise ValueError(f"parameters['path'] ({parameters['path']}) contradicts path={path}")
    if CASE in parameters:
        raise ValueError(f"parameters['{CASE}'] is the case code digest; it is set here")
    w = engine.world(scale)
    O = len(w.options)
    given = {}
    if rpt_schedule is not None:
        if int(rpt_schedule.option_count) != O:
            raise ValueError(f"the RPT schedule's option count {rpt_schedule.option_count} ≠ the world's {O}")
        given["rpt"] = engine.Recorder(ScheduledRPT(engine.lumoda("rpt"), rpt_schedule, np.arange(O)))
    if build_arm is not None:
        given["markdown"] = _build_arm(build_arm, w, parameters.get("season"))
    types = {a: engine._type_name(p) for a, p in given.items()}
    identities = {a: k for a, p in given.items() if (k := engine.policy_identity(p))}
    seed = ia_game.demand_seed(path)
    run_parameters = {**parameters, "path": path, CASE: case_code_digest()}
    content = engine.key_content(name=name, parameters=run_parameters, demand_seed=seed,
                                 operations_seed=engine.SEED, scale=scale, n_days=n_days,
                                 types=types, policies=identities)
    return Prepared(name=name, scale=scale, path=path, demand_seed=seed, n_days=n_days, policies=given,
                    parameters=run_parameters, content=content, key=engine._digest(content))


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


def _writable(cache: Path) -> Path:
    cache = Path(cache)
    forbidden = engine.RUN_DIR.resolve().parent                    # cases/initial-allocation/output
    if cache.resolve().is_relative_to(forbidden):
        raise ValueError(f"Initial allocation's cache is read-only: {cache}")
    return cache


def run(name: str, build_arm: Callable | None, path: int = 0, scale: str = "full", *, parameters: dict,
        rpt_schedule: engine.Schedule | None, cache: Path | None = RUN_DIR, n_days: int | None = None,
        lazy: bool = True):
    """A run (module note); read from the cache without running if it is there. Returns an
    `engine.RunRecord` (`lazy`) or an `engine.Run`. `build_arm` None and `rpt_schedule` None: a Lumoda
    run. `cache=None` turns the cache off (it cannot be lazy). `n_days` is for tests."""
    if cache is not None:
        cache = _writable(cache)
    if lazy and cache is None:
        raise ValueError("a lazy run record needs the cache (cache=None given)")
    h = prepare(name, build_arm, path, scale, parameters=parameters, rpt_schedule=rpt_schedule, n_days=n_days)
    k = engine.run(rpt=h.policies.get("rpt"), markdown=h.policies.get("markdown"), demand_seed=h.demand_seed,
                   operations_seed=engine.SEED, name=h.name, parameters=h.parameters, cache=cache,
                   scale=h.scale, n_days=h.n_days, history=False, lazy=lazy)
    if k.meta["key"] != h.key:
        raise RuntimeError(f"the engine's key differs from the prepared one: {name}")
    return k


def in_cache(h: Prepared, cache: Path = RUN_DIR) -> bool:
    """Is the run complete in `cache` with a matching key (without reading or deleting)."""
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


def rpt_schedule(lumoda_run) -> engine.Schedule:
    """A frozen `engine.Schedule` from the path's Lumoda run's recorded RPT (and markdown) decisions
    (Ruling R4; its identity from its content enters the arm's key). `ValueError` if not a Lumoda run."""
    _is_lumoda(lumoda_run)
    return engine.schedule(lumoda_run).freeze()


def published(r) -> dict[str, pd.DataFrame]:
    """The run's published form (`engine.published_form`: the clean tables + the dirty records of
    publishing; 18 tables). On path p's Lumoda run it is the learning input (Ruling R10)."""
    return engine.published_form({a: r.table(a) for a in r.meta["tables"]}, r.meta["scale"])
