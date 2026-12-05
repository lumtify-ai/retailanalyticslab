"""Game: runs the arms in the v4 engine in the game season (SS25) and measures them (spec §4.5); the
calibration's runner lives here too (Ruling R22).

    ..\\..\\.venv\\Scripts\\python -m initial_allocation.game                          # grid, every block in order
    ..\\..\\.venv\\Scripts\\python -m initial_allocation.game grid --block share       # one block
    ..\\..\\.venv\\Scripts\\python -m initial_allocation.game calibration              # output/calibration.json (Task 7)
    ..\\..\\.venv\\Scripts\\python -m initial_allocation.game cluster_calibration      # output/cluster_calibration.json (no runs)
    ..\\..\\.venv\\Scripts\\python -m initial_allocation.game grid --block cluster     # the cluster arms

This module is outside the run (`engine.RUN_EXCLUDED`): it imports the engine and reads the hidden
truth (the allowed list of `tests/test_leak.py`). The metrics are in `metrics`.

**Grid** (`GRID`; names unique, `tests/test_game.py`). Every arm has `Settings.season = GAME_SEASON`,
path 0 (the published world), Lumoda's replenishment, Lumoda's reactive RPT and markdown decisions,
unless written otherwise. The hold-back share t is relative to the shippable upper bound U (spec
§0/9); "hold 30%" (spec §4.5 share block) is Lumoda's own 30%, t = 0 relative to U (Ruling R27). An
empty `cap` is the calibration's choice (`calibration.json`), effective only for lookalike and
forecast.

    equivalence     lumoda: Lumoda + recorders, the published v4 itself (tests/test_equivalence.py)
    share           equal, lookalike capped / uncapped, forecast capped / uncapped, oracle (t = 0)
    matched         matched_lookalike, matched_forecast: the uncapped arm, t = the share the same
                    arm's capped share run left in the DC (`matched_hold`; Ruling R43). Capped ↔
                    matched = the cap's effect on "who gets it" (the same goods), matched ↔ uncapped
                    t 0 = the effect of holding back
    fixed_schedule  lumoda_scheduled (replays the lumoda run's RPT and markdown decisions on the game
                    options; the same run as the equivalence test) + equal, lookalike, forecast, oracle
                    with the same schedule (`policy.ScheduledRPT`, `ScheduledMarkdown`); lookalike and
                    forecast uncapped (the same goods, Ruling R46: their reactive counterpart is
                    share_*_uncapped)
    hold            t ∈ HOLD_LEVELS × share {lumoda_hold, best} × replenishment {Lumoda, ros}
                    (16; t = 0 included: lumoda_hold t = 0 is Lumoda fitted to U, Ruling R28)
    strategy        uncertainty: share from the best (uncapped), t_o per option (t̄ = 30%); its
                    counterpart is hold_best_t30. γ was calibrated on SS24 with a capped base
                    (game.json `notes`)
    demo            equal, lookalike, forecast × the t > 0 of DEMO_HOLD; lookalike and forecast
                    uncapped (the other demo points are in other blocks; `demo_map`)
    cluster         the cluster arms (the Store Clustering case, spec 2026-10-20 §4.4): cluster_k2
                    (sales volume grade), cluster_k1 (region), cluster_k3 (region × sales volume
                    grid: Lumoda's groups, Ruling R21), cluster_ml (the recommended ML cluster, new
                    store 5-NN), cluster_hidden (the hidden segment: the best structure clustering
                    can reach, a MEASUREMENT-ONLY arm); k1, k2 only on path 0, ml, hidden and k3 on
                    the paths too (Ruling R23; on a path the K3 grid is rebuilt from that path's
                    tables); share = `store_clustering.cluster_share` (the cluster-level lookalike
                    index × store scale), through `OracleArm` (the arm name in the log is "oracle",
                    Ruling R2), t = 0, uncapped: the same goods as Lumoda (⌊U⌋)

"The best" (`make_choice`, Ruling R43; replaces R29): from the share block's uncapped lookalike
and forecast arms (both send the same goods as Lumoda, ⌊U⌋: the difference is only "who gets it";
a capped arm leaves part of U in the DC and becomes an implicit hold-back arm) by the
`calibration.choice` rule (among those less than 0.3 points behind the one with the highest
availability, the one with the lowest season-end leftover); `output/choice.json`. hold, strategy
and demo read it; the choice is rebuilt on every call from the share records in game.json (an old
file is overwritten), and read from the file if there are no records.

**The same run under two names** (`signature`): two `RunSpec`s whose resolved definition (the best,
the calibration's cap, ineffective fields) is the same run once; the second one's record is tied to
the first through the `same_as` field (e.g. hold_best_t00 = the uncapped best of the share block,
demo_<best>_t15 = hold_best_t15).

**Inputs** (`Inputs`, per path, lazy; their results reach the arms through `parameters()`): the
learning table on the earliest initial allocation decision day of the game season
(`calibration.decision_day`) from the closed seasons (`learning.learning_table`); on path 0 FULL from
the published DuckDB, on another path from the published form of the path's `lumoda` run
(`engine.published_form`). `lookalike.learn(..., min_count, season_kind=<the season's kind>)` and
`forecast.Forecaster.train(..., forecast_parameters)` with the calibration's choices. The oracle's
dictionary is the early primary demand of the path's `lumoda` run (`metrics.early_primary_demand`);
the fixed schedule `engine.schedule(lumoda)`. The uncertainty arm's `t_o` with the calibration's
measure (`calibration.uncertainty_measures`) and `calibration.hold_curve` (weight the initial buy,
t̄ = 30%); γ the calibration's choice, 0 (a fixed hold) if the measure's Spearman is ≤ 0.

**Cluster arms** (the `cluster` block; `Inputs.cluster_share`). The clusters: on FULL path 0 from
the Store Clustering case's `clusters.json` in git (`store_clustering.game.read_clusters`; K1, K2,
K3 and ML with `measure=False`, the hidden segment with a separate `measure=True` read); on every
other path (and in the SMALL world) rebuilt from that path's own tables on the same decision day
with the clustering package's functions (`build_clusters`: scope, K1, K2, K3, the ML
recommendation, 5-NN for a new store; no CRM). The hidden segment from the world
(`store_clustering.referee.hidden_segment`). The share dictionary carries every candidate (option,
store) pair of the scope (`calibration.candidate_approx`; `OracleArm` gives 0 to a candidate not in
the dictionary): every cluster arm's dictionary is written to `output/cluster_shares.json`, and the
report checks it against the run's identity and the candidates in its decisions. The cluster
share's settings (the hierarchy's first level `start` and `min_count`, per structure) are chosen
without runs on SS24 (`calibrate_clusters`, `python -m initial_allocation.game cluster_calibration`
→ `output/cluster_calibration.json`; the Initial Allocation R12 pattern: learn from SS23 only,
the clusters with the data of the SS24 decision day, the measure `calibration.share_wape`). The
levels each arm used and the clustering identity are in `game.json` `inputs.cluster`.

The English port of the Store Clustering case (package `store_clustering`) is imported lazily,
only by the functions of the cluster arms: everything else in this module works without it.

**Run and measurement** (`run_one`). `engine.run(..., lazy=True)`, the cache `output/runs/`,
sequential; `parameters` empty (the arm's whole setting and the content identity of the learnt
inputs are in the arm's `parameters()`, they enter the key by themselves). `metrics.compute` also
checks conservation (`RuntimeError` if the engine clipped the arm's decision, Ruling R21). The
result goes to `output/game.json` (name → group, run spec, resolution, signature, key, metrics)
after every run; every finished run to `output/progress.jsonl`. A restarted grid continues from the
cache; a record with the same key and measure code (`measure_code`) is not measured again. The
machine does not sleep in a long run (`keep_awake`).

**Calibration** (`run_calibration`, Task 7). Path 0, FULL: the world, the published tables →
`calibration.without_runs` → `calibration.simulation(calibration_runner(...))` →
`output/calibration.json`. The `lumoda` reference is the equivalence run. In an arm run the
`clip_table` filtered to the calibration season's options must be empty (Ruling R21). The metrics
`calibration_metrics`: `metrics.availability` and `metrics.season_end_leftover_pct` (definitions in
the `metrics` module note; Ruling R23's definition + the DC addition after exit and counting an
option without an arrival from its launch, Task 7 notes).

ORDER. The numbers here do not depend on how ids sort, with these exceptions, keyed canonically
(`initial_allocation.ordering`): the store-id index of the cluster label series (`build_clusters`,
`clusters_json_structures`: `sort_index`), the lists of store ids written to game.json and
cluster_calibration.json (new stores, unlabelled candidates) and the [option, store, share]
listing of `cluster_shares.json`.
"""

import argparse
import functools
import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from retail_analytics import order

from initial_allocation import (calibration, constants, engine, forecast, learning, lookalike, metrics,
                                ordering, source)
from initial_allocation.apportion import pack_units
from initial_allocation.policy import (EqualArm, ForecastArm, LookalikeArm, LumodaHoldArm, OracleArm,
                                       RosReplenishment, ScheduledMarkdown, ScheduledRPT, Settings,
                                       UncertaintyArm)

PROGRESS = constants.OUTPUT / "progress.jsonl"
EQUIVALENCE = "lumoda"
SCHEDULED = "lumoda_scheduled"
BLOCK_ORDER = ("equivalence", "share", "matched", "fixed_schedule", "hold", "strategy", "demo", "cluster")
NEEDS_CHOICE = ("hold", "strategy", "demo")
ARMS = ("lumoda", "lumoda_hold", "equal", "lookalike", "forecast", "oracle", "uncertainty", "best", "cluster")
CAPPABLE = ("lookalike", "forecast")          # in the Turkish order (benzer, tahmin)
MEASURE_VERSION = 1

# Cluster arms: structure → name (the report and the articles name them by run name; the policy class
# is OracleArm, Ruling R2)
CLUSTER_STRUCTURES = {"k2": "sales volume grade (K2)", "k1": "region (K1)",
                      "k3": "region × sales volume grid (K3; Lumoda's groups, merged cells; Ruling R21)",
                      "ml": "the recommended ML cluster (new store 5-NN)",
                      "hidden": "the hidden segment (measurement only: the best structure clustering can reach)"}
# The cluster share's calibration grid without runs (SS24; the Initial Allocation R12 pattern): the
# hierarchy's first level `start` (0 the finest subcategory × price × fit … 4 overall only;
# `cluster_share.HIERARCHY[start:]`) × the minimum sample threshold (the lookalike index's grid). The
# Turkish edition derives the first from `kumeleme.kume_payi.HIYERARSI` at import; here it is written
# out (the clustering package is optional) and `tests/test_game.py` checks it against
# `store_clustering.cluster_share.HIERARCHY` when the package is installed.
CLUSTER_START_GRID = (0, 1, 2, 3, 4)
CLUSTER_MIN_COUNT_GRID = calibration.MIN_COUNT_GRID
CLUSTER_CALIBRATION_FILE = "cluster_calibration.json"
CLUSTER_SHARES_FILE = "cluster_shares.json"
# The run keys before the cluster arms were added (the Initial Allocation cache, ~6 h FULL): the cluster
# block must not change them (spec 2026-10-20 §0/14; `tests/test_game.py::test_existing_runs_from_cache`,
# the report's CONSERVATION section). The Turkish edition holds its own run's keys here; they cannot hold
# in English (the key carries the English code, glossary and data file). The five keys are recorded
# from the English run's share block before the cluster block runs (README, step 2): copy the `key` of
# these runs from output/game.json into EXISTING_KEYS. Until then it is empty and the checks that read
# it are skipped.
EXISTING_KEY_RUNS = ("lumoda", "share_equal", "share_lookalike_uncapped", "share_forecast_uncapped",
                     "share_oracle")
EXISTING_KEYS: dict[str, str] = {}


def _clustering():
    """The Store Clustering case's English package (`store_clustering`), imported on first use: only the
    cluster arms need it."""
    try:
        import store_clustering.cluster_share
        import store_clustering.constants
        import store_clustering.game
        import store_clustering.learn
        import store_clustering.new_store
        import store_clustering.referee  # noqa: F401
    except ImportError as e:
        raise ImportError("the cluster arms need the English port of the Store Clustering case "
                          "(package `store_clustering`; README)") from e
    return store_clustering


def keep_awake() -> None:
    """On Windows keeps the system from sleeping while the process runs (no effect elsewhere)."""
    if sys.platform == "win32":
        import ctypes

        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def demand_seed(path: int, base: int = constants.DEMAND_SEED_BASE) -> int | None:
    """The path's demand seed: path 0 is the published world (None), path p > 0 `base + p`."""
    return None if int(path) == 0 else int(base) + int(path)


def _progress(name: str, seconds: float, from_cache: bool, file: Path | None = PROGRESS, **extra) -> None:
    row = {"name": name, "seconds": round(float(seconds), 1), "from_cache": bool(from_cache),
           "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **extra}
    print(json.dumps(row, ensure_ascii=False, default=str), flush=True)
    if file is not None:
        Path(file).parent.mkdir(parents=True, exist_ok=True)
        with open(file, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _sha(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _file_digest(*paths) -> str:
    return _sha({Path(p).name: hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                 for p in paths})


def _json_value(x):
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        return x.item()
    if isinstance(x, pd.Timestamp):
        return x.date().isoformat()
    raise TypeError(type(x).__name__)


def write_json(path: Path, content: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".writing")
    temp.write_text(json.dumps(content, ensure_ascii=False, indent=1, default=_json_value), encoding="utf-8")
    temp.replace(path)


def read_json(path: Path) -> dict:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# ---------------------------------------------------------------------------
# Calibration metrics and runner (Task 7)
# ---------------------------------------------------------------------------


def calibration_metrics(run, w, cmap, season: str = constants.CALIBRATION_SEASON) -> dict[str, float]:
    """The run's calibration metrics (the definitions of `metrics`), in `season`'s `LINE` cells."""
    opt = source.game_options(w, season)
    sku = metrics.Scope(w, cmap, opt).skus
    shipment = run.table("shipment", metrics.SHIPMENT_COLUMNS, products=sku)
    truth = run.table("truth", ["date", "store_id", "product_id", "demand", "own_sales"], products=sku)
    orders = run.table("purchase_order", ["order_id", "type", "option_id", "actual_delivery", "units"])
    quality = run.table("quality_control", ["order_id", "defective"])
    dc = run.table("dc_stock", ["date", "product_id", "units"], products=sku)
    return {"availability": metrics.availability(truth, shipment, w, cmap, opt),
            "season_end_leftover_pct": metrics.season_end_leftover_pct(shipment, orders, quality, w, cmap, opt, dc)}


def calibration_runner(offline: calibration.Offline, w, cmap, *, cache: Path | None = engine.RUN_DIR,
                       scale: str = "full", n_days: int | None = None, season: str = constants.CALIBRATION_SEASON,
                       progress: Path | None = PROGRESS):
    """The `run_fn(name, spec) -> dict` of `calibration.simulation`: builds the arm
    (`calibration.build_arm`, the base Lumoda's initial allocation), runs it on path 0, checks the
    clipping, measures. `scale`, `n_days`, `season` are for tests."""
    ids = set(w.options["option_id"].astype(str).to_numpy()[source.game_options(w, season)])

    def run_fn(name: str, spec: calibration.CalibrationArm) -> dict:
        t0 = time.perf_counter()
        arm = calibration.build_arm(spec, offline, engine.lumoda("initial_allocation"), cmap)
        common = {"cache": cache, "scale": scale, "n_days": n_days, "lazy": True}
        if arm is None:
            k = engine.run(name="lumoda", parameters={}, **common)
        else:
            k = engine.run(initial_allocation=arm, name=name, parameters=spec.parameters(), **common)
            clip = engine.clip_table(k, w)
            clip = clip[clip["option_id"].astype(str).isin(ids).to_numpy()]
            if len(clip):
                raise RuntimeError(f"{name}: the engine clipped {len(clip)} (option, store) on the calibration "
                                   "options (the arms must fit U; Ruling R21)")
        result = calibration_metrics(k, w, cmap, season)
        seconds = time.perf_counter() - t0
        extra = {"total_seconds": round(seconds, 1), "engine_seconds": k.meta.get("engine_seconds"),
                 "run_seconds": k.meta.get("total_seconds"), "peak_memory_gb": k.meta.get("peak_memory_gb"),
                 "from_cache": bool(k.from_cache), "key": k.meta["key"]}
        _progress(name, seconds, k.from_cache, progress, block="calibration", **result)
        return {**result, **extra}

    return run_fn


def run_calibration(path: Path = calibration.FILE) -> dict:
    """The real calibration (path 0, FULL): the choice without runs, then 7 FULL runs (+ the cached
    `lumoda`)."""
    t0 = time.perf_counter()
    w = engine.world("full")
    cmap = source.build_map(w)
    con = source.connect()
    try:
        tables = source.published_tables(con)
    finally:
        con.close()
    offline = calibration.without_runs(tables, w)
    del tables
    t1 = time.perf_counter()
    print(f"without runs: {t1 - t0:.0f} s; min_count {offline.min_count}, forecast {offline.forecast_parameters}, "
          f"source {offline.source}, measure {offline.uncertainty_measure}", flush=True)
    sim = calibration.simulation(calibration_runner(offline, w, cmap), offline)
    t2 = time.perf_counter()
    calibration.write(offline, sim, path, without_runs_seconds=round(t1 - t0, 1),
                      simulation_seconds=round(t2 - t1, 1), total_seconds=round(t2 - t0, 1))
    return calibration.read(path)


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunSpec:
    """One grid run (module note).

    arm       `ARMS`: "lumoda" (Lumoda itself), "lumoda_hold", "equal", "lookalike", "forecast",
              "oracle", "uncertainty" (base the best), "best" (the arm of `choice.json`)
    hold      t (relative to U; ignored in uncertainty, t_o)
    cap       the coverage cap; None is the calibration's choice (effective only in lookalike and
              forecast; in best and uncertainty the cap of `choice`)
    repl      "lumoda" | "ros" (`policy.RosReplenishment`)
    schedule  fixed schedule: the lumoda run's RPT and markdown decisions on the game options
    path      the demand path (`demand_seed`)
    hold_source  matched hold-back: t is the share this share run (the same arm, capped) left in the
              DC (`matched_hold`); `hold` stays None, `run_all` resolves it
    cluster   the clustering structure in a cluster arm (`CLUSTER_STRUCTURES`); None in the other arms"""

    name: str
    arm: str
    hold: float | None = 0.0
    cap: bool | None = None
    repl: str = "lumoda"
    schedule: bool = False
    path: int = 0
    hold_source: str | None = None
    cluster: str | None = None

    def __post_init__(self):
        if self.arm not in ARMS:
            raise ValueError(f"unknown arm: {self.arm!r}")
        if (self.arm == "cluster") != (self.cluster is not None):
            raise ValueError("the cluster field only, and always, in the cluster arm")
        if self.cluster is not None and self.cluster not in CLUSTER_STRUCTURES:
            raise ValueError(f"unknown clustering structure: {self.cluster!r}")
        if self.arm == "cluster" and (self.hold != 0.0 or self.cap is not None or self.repl != "lumoda"
                                      or self.schedule):
            raise ValueError("the cluster arm is t = 0, uncapped, Lumoda's replenishment, reactive schedule "
                             "(the same goods)")
        if self.repl not in ("lumoda", "ros"):
            raise ValueError(f"unknown replenishment: {self.repl!r}")
        if self.arm == "lumoda" and (self.hold or self.repl != "lumoda"):
            raise ValueError("the lumoda arm is Lumoda itself: lumoda_hold for hold-back and ros")
        if self.hold_source is not None and (self.arm not in CAPPABLE or self.cap is not False):
            raise ValueError("a matched hold-back only in uncapped lookalike and forecast")
        if self.hold is None and self.hold_source is None:
            raise ValueError("hold may be empty only in a matched hold-back (hold_source)")


def _t(t: float) -> str:
    return f"t{round(t * 100):02d}"


def _hold() -> tuple[RunSpec, ...]:
    return tuple(RunSpec(f"hold_{src}_{_t(t)}{'_ros' if r == 'ros' else ''}",
                         "lumoda_hold" if src == "lumoda" else "best", hold=t, repl=r)
                 for src in ("lumoda", "best") for t in constants.HOLD_LEVELS for r in ("lumoda", "ros"))


GRID: dict[str, tuple[RunSpec, ...]] = {
    "equivalence": (RunSpec(EQUIVALENCE, "lumoda"),),
    "share": (RunSpec("share_equal", "equal"),
              RunSpec("share_lookalike_capped", "lookalike", cap=True),
              RunSpec("share_lookalike_uncapped", "lookalike", cap=False),
              RunSpec("share_forecast_capped", "forecast", cap=True),
              RunSpec("share_forecast_uncapped", "forecast", cap=False),
              RunSpec("share_oracle", "oracle")),
    "matched": tuple(RunSpec(f"matched_{k}", k, hold=None, cap=False, hold_source=f"share_{k}_capped")
                     for k in CAPPABLE),
    "fixed_schedule": (RunSpec(SCHEDULED, "lumoda", schedule=True), RunSpec("fixed_equal", "equal", schedule=True),
                       RunSpec("fixed_lookalike", "lookalike", schedule=True, cap=False),
                       RunSpec("fixed_forecast", "forecast", schedule=True, cap=False),
                       RunSpec("fixed_oracle", "oracle", schedule=True)),
    "hold": _hold(),
    "strategy": (RunSpec("uncertainty", "uncertainty"),),
    "demo": tuple(RunSpec(f"demo_{k}_{_t(t)}", k, hold=t, cap=False if k in CAPPABLE else None)
                  for k in ("equal", "lookalike", "forecast") for t in constants.DEMO_HOLD if t > 0),
    "cluster": tuple(RunSpec(f"cluster_{s}", "cluster", cluster=s) for s in CLUSTER_STRUCTURES),
}

# Paths (`initial_allocation.paths`): the arms run on every path (short name → the grid run on path 0)
PATH_ARMS = ("lumoda", "equal", "lookalike", "forecast", "oracle")
# The cluster arms on the paths (short name = the name on path 0): the recommended ML cluster and the
# hidden segment (spec §4.4), Lumoda's groups (the K3 region × sales volume grid, Ruling R23: ML ↔ grid
# is the series' central comparison). On a path the clusters are built from that path's tables
# (`build_clusters`); on path 0 the same RunSpec (the grid's key)
PATH_CLUSTER_ARMS = ("cluster_ml", "cluster_hidden", "cluster_k3")


def all_run_specs() -> dict[str, RunSpec]:
    return {s.name: s for block in GRID.values() for s in block}


def lumoda_name(path: int) -> str:
    return EQUIVALENCE if int(path) == 0 else f"p{int(path)}_{EQUIVALENCE}"


def path_list(path: int, cal: dict) -> list[tuple[str, RunSpec]]:
    """(short name, `RunSpec`): on path 0 the grid's runs (the same key), on path p with the `p<p>_`
    prefix. Lookalike and forecast uncapped (Ruling R44: the same goods; the cap's effect is in the
    matched block on path 0); then the cluster arms (`PATH_CLUSTER_ARMS`). `cal` for the signature."""
    every = all_run_specs()
    if int(path) == 0:
        names = {"lumoda": EQUIVALENCE, "equal": "share_equal", "lookalike": "share_lookalike_uncapped",
                 "forecast": "share_forecast_uncapped", "oracle": "share_oracle"}
        return [(k, every[names[k]]) for k in PATH_ARMS] + [(k, every[k]) for k in PATH_CLUSTER_ARMS]
    return ([(k, RunSpec(lumoda_name(path) if k == "lumoda" else f"p{path}_{k}", k, path=int(path),
                         cap=False if k in CAPPABLE else None)) for k in PATH_ARMS]
            + [(k, replace(every[k], name=f"p{path}_{k}", path=int(path))) for k in PATH_CLUSTER_ARMS])


def run_count() -> dict[str, int]:
    """The number of runs of the grid (path 0, names; the same run under two names counts twice: an
    upper bound) and of the paths."""
    path0 = sum(len(b) for b in GRID.values())
    paths = (constants.PATH_COUNT - 1) * (len(PATH_ARMS) + len(PATH_CLUSTER_ARMS))
    return {"path0": path0, "paths": paths, "total": path0 + paths}


def resolve(s: RunSpec, cal: dict, choice: dict | None) -> dict:
    """The RunSpec's resolved definition: the best arm, the calibration's cap, ineffective fields off.
    Two `RunSpec`s with the same resolution are the same run (`signature`)."""
    arm = s.arm
    if arm in ("best", "uncertainty"):
        if choice is None:
            raise RuntimeError(f"{s.name}: the best arm has not been chosen (the share block first; "
                               "output/choice.json)")
    if s.hold is None and arm != "uncertainty":
        raise RuntimeError(f"{s.name}: the matched hold-back is not resolved ({s.hold_source}; run_all resolves it)")
    base = choice["arm"] if arm == "uncertainty" else None
    if arm in ("best", "uncertainty"):
        cap = bool(choice["cap"])                    # the best's own cap (R43: uncapped)
        cap_arm = choice["arm"]
    else:
        cap = bool(cal["cap"] if s.cap is None else s.cap)
        cap_arm = arm
    if arm == "best":
        arm = choice["arm"]
    cap = cap if cap_arm in CAPPABLE else False
    hold = None if arm == "uncertainty" else float(s.hold)
    c = {"arm": arm, "base": base, "hold": hold, "cap": cap, "repl": s.repl, "schedule": bool(s.schedule),
         "path": int(s.path)}
    if arm == "cluster":           # only in the cluster arm: the other arms' resolution (and signature) does not change
        c["cluster"] = s.cluster
    return c


def signature(resolution: dict) -> str:
    return _sha(resolution)[:20]


# ---------------------------------------------------------------------------
# Setup and inputs
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Setup:
    """Where and how the runs are made (FULL, the game season by default; the tests use the SMALL
    world). `cluster_recommendation` is for tests only: the ~10 stores of the SMALL world do not fit
    the clustering recommendation's rule (k ≥ 3, the smallest cluster ≥ 3); the `k_range` /
    `smallest` of `store_clustering.learn.recommend` (None: the clustering constants)."""

    scale: str = "full"
    cache: Path = engine.RUN_DIR
    output: Path = constants.OUTPUT
    n_days: int | None = None
    season: str = constants.GAME_SEASON
    progress: bool = True
    cluster_recommendation: dict | None = None

    @property
    def progress_path(self) -> Path | None:
        return Path(self.output) / "progress.jsonl" if self.progress else None

    @property
    def game_path(self) -> Path:
        return Path(self.output) / "game.json"

    @property
    def choice_path(self) -> Path:
        return Path(self.output) / "choice.json"

    def is_published(self, path: int) -> bool:
        """Path 0 in the FULL world learns from the published DuckDB; every other path from the
        published form of the lumoda run."""
        return int(path) == 0 and self.scale == "full" and self.n_days is None

    def run(self, path: int, name: str, **policies):
        return engine.run(**policies, name=name, parameters={}, demand_seed=demand_seed(path),
                          cache=self.cache, scale=self.scale, n_days=self.n_days, lazy=True)


def uncertainty_gamma(cal: dict) -> float:
    """The calibration's γ; 0 if the chosen uncertainty measure's Spearman is ≤ 0 (or missing): with
    no signal the curve is flat and the uncertainty arm holds a fixed t̄ (Task 7 note)."""
    rho = cal.get("uncertainty_spearman")
    return float(cal["gamma"]) if rho is not None and np.isfinite(rho) and rho > 0 else 0.0


# ---------------------------------------------------------------------------
# Cluster arms: clusters, cluster share, calibration (the Store Clustering case, spec 2026-10-20 §4.4)
# ---------------------------------------------------------------------------


def _memory_connection(tables) -> duckdb.DuckDBPyConnection:
    """Registers the published-form tables (DataFrames) on an in-memory DuckDB connection: the input of
    the clustering package (`store_clustering.game.inputs`) is a connection."""
    con = duckdb.connect(":memory:")
    for name in ("sales", "stock", "store", "store_event", "product"):
        con.register(name, tables[name])
    return con


def _cluster_info(e: pd.Series, source_name: str, **extra) -> dict:
    sc = _clustering()
    size = e.astype(str).value_counts()
    return {"source": source_name, "identity": sc.learn.partition_identity(e), "stores": int(len(e)),
            "group": int(e.nunique()), "sizes": sorted((int(n) for n in size.to_numpy()), reverse=True), **extra}


def _by_store(s: pd.Series) -> pd.Series:
    """`s` with its store-id index in canonical order (the Turkish `sort_index()`)."""
    return ordering.sort_index(s, {0: "store_id"})


def build_clusters(tables, decision_day, hidden: pd.Series, recommendation_settings: dict | None = None) -> dict:
    """The structures built on the decision day (only with the published-form data up to that day) by
    the clustering package's functions: `{"label": {structure: store_id → cluster}, "info":
    {structure: …}}` (`CLUSTER_STRUCTURES`).

    tables     a connection to the published v4 or the `sales`, `stock`, `store`, `store_event`,
               `product` DataFrames (the published form of a path's `lumoda` run)
    hidden     store → hidden segment (`store_clustering.referee.hidden_segment`; measurement-only arm)
    recommendation_settings  the `k_range` / `smallest` of `store_clustering.learn.recommend` (tests
               only; `Setup.cluster_recommendation`)

    The same steps as the clustering case's run (`store_clustering.game.run`): scope, K1 region, K2
    sales volume grade, K3, the ML cluster chosen from the recommendation's S1/S2 candidates, 5-NN with
    the statics for a new store (`new_store.assign`)."""
    sc = _clustering()
    con = tables if isinstance(tables, duckdb.DuckDBPyConnection) else _memory_connection(tables)
    decision = pd.Timestamp(decision_day).normalize()
    try:
        g = sc.game.inputs(con, decision)
    finally:
        if con is not tables:
            con.close()
    k = g["scope"]
    o = sc.learn.recommend(None, k, None, decision,
                           features={a: g["X"][a] for a in sc.learn.RECOMMENDED_FAMILIES},
                           **(recommendation_settings or {}))
    new, clusterable = k[k["new"]], k[k["clusterable"]]
    assignment = sc.new_store.assign(new, clusterable, o.label) if len(new) else pd.Series(dtype=object)
    ml = _by_store(pd.concat([o.label, assignment]))
    ids = list(k["store_id"].astype(str))
    missing = ordering.sort_values(set(ids) - set(hidden.index.astype(str)), "store_id")
    if missing:
        raise ValueError(f"a scope store without a hidden segment: {missing}")
    label = {"k2": g["k2"], "k1": g["k1"], "k3": g["k3"], "ml": ml, "hidden": hidden.loc[ids]}
    source_name = f"rebuilt ({decision.date().isoformat()})"
    info = {s: _cluster_info(e, source_name) for s, e in label.items()}
    info["ml"].update(family=o.family, method=o.method, k=int(o.k), recommendation_identity=o.identity,
                      new_assignment={str(m): int(c) for m, c in assignment.items()})
    info["_scope"] = {"decision_day": decision.date().isoformat(), "candidate": len(ids),
                      "clustered": int(len(clusterable)),
                      "new": ordering.sort_values(new["store_id"].astype(str), "store_id")}
    return {"label": {s: e.copy() for s, e in label.items()}, "info": info}


def clusters_json_structures(decision_day, path=None) -> dict:
    """FULL path 0: the decision-day mappings of `clusters.json` in git (Ruling R3); in the form of
    `build_clusters`. K1, K2, K3, ML through `read_clusters(measure=False)` (the hidden field is never
    seen); the hidden segment with a separate read. `path` None is the clustering case's
    `CLUSTERS`."""
    sc = _clustering()
    path = sc.game.CLUSTERS if path is None else path
    k = sc.game.read_clusters(path, measure=False)
    decision = pd.Timestamp(decision_day).normalize()
    if pd.Timestamp(k["decision_day"]) != decision:
        raise ValueError(f"clusters.json decision day {k['decision_day']}, the game's decision day {decision.date()}")
    hidden = sc.game.read_clusters(path, measure=True)[sc.game.HIDDEN_FIELD]["label"]
    ml = {**k["ml"]["label"], **k["ml"]["new_store"]["assignment"]}
    label = {"k2": pd.Series(k["rule"]["k2"]["label"]), "k1": pd.Series(k["rule"]["k1"]["label"]),
             "k3": pd.Series(k["rule"]["k3"]["label"]),
             "ml": _by_store(pd.Series(ml)), "hidden": _by_store(pd.Series(hidden))}
    info = {s: _cluster_info(e, "clusters.json") for s, e in label.items()}
    info["ml"].update(family=k["ml"]["family"], method=k["ml"]["method"], k=int(k["ml"]["k"]),
                      recommendation_identity=k["ml"]["identity"],
                      new_assignment=dict(k["ml"]["new_store"]["assignment"]))
    info["_scope"] = {"decision_day": decision.date().isoformat(), "candidate": len(label["k1"]),
                      "clustered": len(k["scope"]["clustered"]),
                      "new": ordering.sort_values(k["scope"]["new"], "store_id"),
                      "clusters_json_code": k["code"]}
    return {"label": label, "info": info}


def cluster_learning_table(table: pd.DataFrame, w) -> pd.DataFrame:
    """`learning.learning_table` → the input of `cluster_share` (its module note): `option` becomes the
    option_id, `store` the store_id; the other columns unchanged."""
    oid = w.options["option_id"].astype(str).to_numpy()
    sid = w.stores["store_id"].astype(str).to_numpy()
    t = table.copy()
    t["option"] = oid[table["option"].to_numpy(dtype=np.int64)]
    t["store_id"] = sid[table["store"].to_numpy(dtype=np.int64)]
    return t


def cluster_candidates(w, cmap, options) -> dict[str, list[str]]:
    """option_id → candidate stores: the pre-decision approximation of the arm's candidate set
    (`calibration.candidate_approx`; without the closing decision and today's openness, it covers the
    real candidate set)."""
    oid = w.options["option_id"].astype(str).to_numpy()
    sid = w.stores["store_id"].astype(str).to_numpy()
    return {str(oid[o]): [str(m) for m in sid[np.flatnonzero(calibration.candidate_approx(w, cmap, int(o)))]]
            for o in np.asarray(options, dtype=np.int64)}


def cluster_option_table(w, options) -> pd.DataFrame:
    """The new options' `option_id` + attributes (the input of `cluster_share.shares`)."""
    opt = np.asarray(options, dtype=np.int64)
    return learning.option_attributes(w, opt).assign(
        option_id=w.options["option_id"].astype(str).to_numpy()[opt])


def cluster_dict(table: pd.DataFrame, label: pd.Series, attrs: pd.DataFrame, candidates: dict, start: int,
                 min_count: int, season_kind: str) -> tuple[dict, dict]:
    """A structure's cluster share dictionary (`OracleArm.early_demand`) and its information. A
    candidate without a label (outside the scope: a closing decision taken by the decision day) does
    not enter the dictionary and is counted in the information; the engine's real candidate set leaves
    these stores out anyway (the report checks it against the run's decisions)."""
    sc = _clustering()
    cs = sc.cluster_share
    e = cs.learn(table, label, int(min_count), cs.HIERARCHY[int(start):], season_kind=season_kind).freeze()
    scale = cs.scale(table, label, season_kind=season_kind)
    labelled = set(e.label)
    outside = ordering.sort_values({m for ms in candidates.values() for m in ms} - labelled, "store_id")
    cand = {o: [m for m in ms if m in labelled] for o, ms in candidates.items()}
    p = e.shares(attrs, cand, scale)
    level = e.levels(attrs)
    count = pd.Series(list(level.values()), dtype=np.int64).value_counts().sort_index()
    median = cs.median_scaled(table, label, season_kind=season_kind)
    info = {"start": int(start), "min_count": int(min_count),
            "hierarchy": [list(d) for d in e.hierarchy],
            "level": {" × ".join(e.hierarchy[int(d)]) or "overall": int(n) for d, n in count.items()},
            "level_full": {str(int(start) + int(d)): int(n) for d, n in count.items()},     # HIERARCHY index
            "index": e.identity, "pairs": len(p), "zero_share": int(sum(v == 0 for v in p.values())),
            "unlabelled_candidates": outside, "median_scaled": {m: scale[m] for m in median},
            "share": OracleArm(None, None, early_demand=p).parameters()["early_demand"]}
    return p, info


def _long_share(p: dict, w) -> pd.DataFrame:
    """(option_id, store_id) → share dictionary, in the `option, store, share` form of
    `calibration.share_wape`."""
    oi = pd.Index(w.options["option_id"].astype(str))
    si = pd.Index(w.stores["store_id"].astype(str))
    o, m = zip(*p) if p else ((), ())
    return pd.DataFrame({"option": oi.get_indexer(list(o)).astype(np.int64),
                         "store": si.get_indexer(list(m)).astype(np.int64),
                         "share": np.array(list(p.values()), dtype=float)})


def cluster_at_grid_edge(rows: list[dict], chosen: dict) -> bool:
    """Whether the chosen `min_count` is at the edge of the grid and strictly better than its neighbour at
    the same `start` (a tie is not an edge; the Ruling R24/R25 pattern). Not an edge if extending the
    grid cannot change the result: at the upper edge every option is already at the overall level (a
    larger threshold gives the same share), at the lower edge already at the hierarchy's first (`start`)
    level. `level_full`: `cluster_share.HIERARCHY` index → number of options."""
    grid = list(CLUSTER_MIN_COUNT_GRID)
    i = grid.index(chosen["min_count"])
    if i not in (0, len(grid) - 1):
        return False
    levels = {int(d) for d, n in chosen["level_full"].items() if n}
    bound = int(chosen["start"]) if i == 0 else len(CLUSTER_START_GRID) - 1
    if levels <= {bound}:
        return False
    neighbour = grid[1] if i == 0 else grid[-2]
    w = next(r["wape"] for r in rows if r["structure"] == chosen["structure"] and r["start"] == chosen["start"]
             and r["min_count"] == neighbour)
    return bool(chosen["wape"] < w)


def calibrate_clusters(learnt: pd.DataFrame, truth: pd.DataFrame, structures: dict, w, cmap,
                       season: str = constants.CALIBRATION_SEASON) -> dict:
    """The choice without runs (module note): for every structure the hierarchy's first level `start` ∈
    `CLUSTER_START_GRID` × `min_count` ∈ `CLUSTER_MIN_COUNT_GRID`, the measure `calibration.share_wape`
    (weighted by the initial buy; the true share is the season's censoring-corrected first 6 weeks of
    demand); the smallest WAPE, on a tie the grid order (the finer level first, the smaller threshold
    first). `learnt` from the seasons closed on the season's decision day (`learning.learning_table`),
    `structures` the clusters on the same decision day (`build_clusters`)."""
    sc = _clustering()
    opt = source.game_options(w, season)
    attrs = cluster_option_table(w, opt)
    candidates = cluster_candidates(w, cmap, opt)
    initial_buy = pd.Series(np.asarray(w.initial_buy, dtype=float)[opt], index=opt)
    table = cluster_learning_table(learnt, w)
    season_kind = season[:2]
    rows, choice = [], {}
    for structure in CLUSTER_STRUCTURES:
        lab = structures["label"][structure]
        best = None
        for start in CLUSTER_START_GRID:
            for min_count in CLUSTER_MIN_COUNT_GRID:
                p, b = cluster_dict(table, lab, attrs, candidates, start, min_count, season_kind)
                long = _long_share(p, w)
                r = {"structure": structure, "start": start, "min_count": int(min_count),
                     "wape": float(calibration.share_wape(long, truth, initial_buy)),
                     "n_option": int(len(calibration.option_wape(long, truth))), "level": b["level"],
                     "level_full": b["level_full"], "unlabelled_candidates": len(b["unlabelled_candidates"])}
                rows.append(r)
                if best is None or r["wape"] < best["wape"]:
                    best = r
        choice[structure] = {"start": best["start"], "min_count": best["min_count"], "wape": best["wape"],
                             "hierarchy": [list(d) for d in sc.cluster_share.HIERARCHY[best["start"]:]],
                             "level": best["level"], "at_grid_edge": cluster_at_grid_edge(rows, best)}
    return {"season": season, "decision_day": None, "choice": choice, "table": rows,
            "clusters": {s: b for s, b in structures["info"].items()},
            "grid": {"start": list(CLUSTER_START_GRID), "min_count": list(CLUSTER_MIN_COUNT_GRID)},
            "hierarchy": [list(d) for d in sc.cluster_share.HIERARCHY],
            "rule": "the smallest share WAPE per structure (SS24, without runs); on a tie the finer level "
                    "and the smaller threshold first"}


def run_cluster_calibration(output: Path = constants.OUTPUT) -> dict:
    """The cluster share's calibration without runs (path 0, FULL, SS24; no simulation):
    `output/cluster_calibration.json`."""
    sc = _clustering()
    t0 = time.perf_counter()
    w = engine.world("full")
    cmap = source.build_map(w)
    con = source.connect()
    try:
        tables = source.published_tables(con)
        season = constants.CALIBRATION_SEASON
        decision = calibration.decision_day(tables, w, season)
        if decision != sc.constants.CALIBRATION_DECISION_DAY:
            raise ValueError(f"SS24 decision day {decision.date()}, clustering "
                             f"{sc.constants.CALIBRATION_DECISION_DAY.date()}")
        truth = calibration.early_truth(tables, w, season)
        learnt = learning.learning_table(tables, w, decision)
        seasons = learning.closed_seasons(w, tables, decision)
        del tables
        structures = build_clusters(con, decision, sc.referee.hidden_segment(w))
    finally:
        con.close()
    d = calibrate_clusters(learnt, truth, structures, w, cmap, season)
    d.update(decision_day=decision.date().isoformat(), closed_seasons=seasons, learning_rows=int(len(learnt)),
             total_seconds=round(time.perf_counter() - t0, 1))
    write_json(Path(output) / CLUSTER_CALIBRATION_FILE, d)
    return d


def read_cluster_calibration(output: Path = constants.OUTPUT) -> dict:
    d = read_json(Path(output) / CLUSTER_CALIBRATION_FILE)
    if not d:
        raise RuntimeError(f"no {CLUSTER_CALIBRATION_FILE}: first `python -m initial_allocation.game "
                           "cluster_calibration`")
    return d


def _option_store_key(row: list) -> tuple:
    """Sort key of an [option_id, store_id, share] row in canonical order (the Turkish `sorted`)."""
    return (order.key("option_id", row[0]), order.key("store_id", row[1]), row[2])


def write_cluster_dict(output: Path, name: str, p: dict, info: dict) -> None:
    """The cluster arm's share dictionary into `output/cluster_shares.json` (name → identity, info,
    [option, store, share])."""
    path = Path(output) / CLUSTER_SHARES_FILE
    d = read_json(path)
    d[name] = {"share": info["share"], "structure": info.get("structure"), "path": info.get("path"),
               "shares": sorted(([o, m, float(v)] for (o, m), v in p.items()), key=_option_store_key)}
    write_json(path, d)


class Inputs:
    """A path's learnt inputs that go to the arms (module note), lazy; tests may give them directly
    (`index=`, `forecaster=`, `oracle=`, `t_o=`, `cluster_calibration=`, `cluster_structures=`)."""

    def __init__(self, path: int, setup: Setup, cal: dict, **given):
        self.path, self.setup, self.cal = int(path), setup, cal
        unknown = set(given) - {"index", "forecaster", "oracle", "t_o", "schedule", "cluster_calibration",
                                "cluster_structures"}
        if unknown:
            raise TypeError(f"unknown input: {sorted(unknown)}")
        self.__dict__.update(given)
        self.info: dict = {}
        self._cluster_shares: dict = {}

    @functools.cached_property
    def w(self):
        return engine.world(self.setup.scale)

    @functools.cached_property
    def cmap(self):
        return source.build_map(self.w)

    @functools.cached_property
    def options(self) -> np.ndarray:
        return source.game_options(self.w, self.setup.season)

    @functools.cached_property
    def lumoda(self):
        """The path's `lumoda` run (the realised history; learning, oracle and schedule come from it)."""
        return self.setup.run(self.path, lumoda_name(self.path))

    def _tables(self) -> dict:
        if self.setup.is_published(self.path):
            con = source.connect()
            try:
                return source.published_tables(con)
            finally:
                con.close()
        dirtied = ("sales", "stock", "shipment")
        t = engine.published_form({a: self.lumoda.table(a) for a in dirtied}, self.setup.scale)
        t.update({a: self.lumoda.table(a) for a in source.DAILY_TABLES if a not in dirtied})
        return t

    @functools.cached_property
    def learning_table(self) -> pd.DataFrame:
        t0 = time.perf_counter()
        tables = self._tables()
        decision = calibration.decision_day(tables, self.w, self.setup.season)
        seasons = learning.closed_seasons(self.w, tables, decision)
        table = learning.learning_table(tables, self.w, decision)
        del tables
        self.info.update(decision_day=decision.date().isoformat(), closed_seasons=seasons,
                         learning_rows=int(len(table)),
                         source="published" if self.setup.is_published(self.path) else self.lumoda.meta["key"])
        _progress(f"p{self.path}_learning", time.perf_counter() - t0, False, self.setup.progress_path,
                  decision_day=self.info["decision_day"], rows=int(len(table)))
        return table

    @functools.cached_property
    def index(self):
        return lookalike.learn(self.learning_table, int(self.cal["min_count"]),
                               season_kind=self.setup.season[:2]).freeze()

    @functools.cached_property
    def forecaster(self):
        t0 = time.perf_counter()
        f = forecast.Forecaster.train(self.learning_table, self.w.stores,
                                      dict(self.cal["forecast_parameters"])).freeze()
        _progress(f"p{self.path}_forecast_training", time.perf_counter() - t0, False, self.setup.progress_path)
        return f

    @functools.cached_property
    def oracle(self) -> dict:
        e = metrics.early_primary_demand(self.lumoda, self.w, self.cmap, self.setup.season)
        return {(o, m): float(t) for o, m, t in e.itertuples(index=False)}

    @functools.cached_property
    def schedule(self):
        return engine.schedule(self.lumoda, self.w).freeze()

    @functools.cached_property
    def t_o(self) -> dict:
        name = self.cal["uncertainty_measure"]
        u = calibration.uncertainty_measures(self.index, self.forecaster, self.w, self.cmap, self.options)[name]
        ids = self.w.options["option_id"].astype(str).to_numpy()[self.options]
        weight = pd.Series(np.asarray(self.w.initial_buy, dtype=float)[self.options], index=ids)
        g = uncertainty_gamma(self.cal)
        t = calibration.hold_curve(pd.Series(np.asarray(u, dtype=float), index=ids), weight, g,
                                   float(self.cal.get("tbar", constants.UNCERTAINTY_TBAR)))
        self.info.update(uncertainty={"measure": name, "gamma": g, "t_min": float(t.min()), "t_max": float(t.max()),
                                      "t_mean": float((t * weight).sum() / weight.sum())})
        return {str(o): float(v) for o, v in t.items()}

    # --- cluster arms ---------------------------------------------------------

    @functools.cached_property
    def cluster_calibration(self) -> dict:
        """The cluster share's SS24 choices without runs (`output/cluster_calibration.json`)."""
        return read_cluster_calibration(self.setup.output)

    @functools.cached_property
    def cluster_structures(self) -> dict:
        """The path's clusters (module note): FULL path 0 `clusters.json`, every other path from its own
        tables."""
        t0 = time.perf_counter()
        if self.setup.is_published(self.path):
            self.learning_table                         # the decision day (from the published shipments) enters the info
            y = clusters_json_structures(self.info["decision_day"])
        else:
            sc = _clustering()
            tables = self._tables()
            decision = calibration.decision_day(tables, self.w, self.setup.season)
            y = build_clusters(tables, decision, sc.referee.hidden_segment(self.w),
                               self.setup.cluster_recommendation)
            del tables
        _progress(f"p{self.path}_clusters", time.perf_counter() - t0, False, self.setup.progress_path,
                  source=y["info"]["k1"]["source"])
        return y

    def cluster_share(self, structure: str) -> dict:
        """The structure's cluster share dictionary (`(option_id, store_id) → share`; every candidate of the
        game season), once."""
        if structure not in self._cluster_shares:
            ch = self.cluster_calibration["choice"][structure]
            p, b = cluster_dict(cluster_learning_table(self.learning_table, self.w),
                                self.cluster_structures["label"][structure],
                                cluster_option_table(self.w, self.options),
                                cluster_candidates(self.w, self.cmap, self.options), ch["start"], ch["min_count"],
                                self.setup.season[:2])
            b.update(structure=structure, path=self.path, clustering=self.cluster_structures["info"][structure],
                     cluster_calibration={"start": ch["start"], "min_count": ch["min_count"], "wape": ch.get("wape")})
            self.info.setdefault("cluster", {})[structure] = b
            self._cluster_shares[structure] = (p, b)
        return self._cluster_shares[structure][0]

    def cluster_info(self, structure: str) -> dict:
        self.cluster_share(structure)
        return self._cluster_shares[structure][1]


def build_policy(s: RunSpec, inputs: Inputs, cal: dict, choice: dict | None) -> dict:
    """The RunSpec's engine hooks (`initial_allocation`, `replenishment`, `rpt`, `markdown`; Lumoda's if
    not given)."""
    c = resolve(s, cal, choice)
    cmap, season = inputs.cmap, inputs.setup.season
    base = engine.lumoda("initial_allocation")

    def build_arm(arm: str, hold: float):
        settings = Settings(season=season, hold=hold, cap=c["cap"])
        if arm == "lumoda_hold":
            return LumodaHoldArm(base, cmap, settings)
        if arm == "equal":
            return EqualArm(base, cmap, settings)
        if arm == "lookalike":
            return LookalikeArm(base, cmap, settings, index=inputs.index)
        if arm == "forecast":
            return ForecastArm(base, cmap, settings, forecaster=inputs.forecaster)
        if arm == "oracle":
            return OracleArm(base, cmap, settings, early_demand=inputs.oracle)
        if arm == "cluster":                      # the share is given from outside (OracleArm, Ruling R2): the cluster share
            return OracleArm(base, cmap, settings, early_demand=inputs.cluster_share(c["cluster"]))
        raise ValueError(f"cannot build the arm: {arm!r}")

    hooks = {}
    if c["arm"] == "uncertainty":
        hooks["initial_allocation"] = UncertaintyArm(build_arm(c["base"], 0.0), inputs.t_o)
    elif c["arm"] != "lumoda":
        hooks["initial_allocation"] = build_arm(c["arm"], c["hold"])
    if c["repl"] == "ros":
        hooks["replenishment"] = RosReplenishment(engine.lumoda("replenishment"), cmap, season)
    if c["schedule"]:
        hooks["rpt"] = ScheduledRPT(engine.lumoda("rpt"), inputs.schedule, inputs.options)
        hooks["markdown"] = ScheduledMarkdown(engine.lumoda("markdown"), inputs.schedule, inputs.options)
    return hooks


# ---------------------------------------------------------------------------
# Run and measurement
# ---------------------------------------------------------------------------

# The digest of the measurement code once at import (even if the file changes while the process runs,
# the record carries the digest of the code that ran in that process)
METRICS_DIGEST = _file_digest(metrics.__file__, calibration.__file__)


def measure_code() -> str:
    return _sha({"metrics": METRICS_DIGEST, "version": MEASURE_VERSION})


def run_one(s: RunSpec, inputs: Inputs, cal: dict, choice: dict | None, previous: dict | None = None):
    """The run (from the cache or new) and its measurement; (`RunRecord`, record dictionary). With
    `previous` (this run's old record) whose key and measure code hold, it is not measured again."""
    if s.path != inputs.path:
        raise ValueError(f"{s.name}: path {s.path}, inputs path {inputs.path}")
    t0 = time.perf_counter()
    c = resolve(s, cal, choice)
    hooks = build_policy(s, inputs, cal, choice)
    if c["arm"] == "cluster":
        write_cluster_dict(inputs.setup.output, s.name, inputs.cluster_share(c["cluster"]),
                           inputs.cluster_info(c["cluster"]))
    k = inputs.setup.run(s.path, s.name, **hooks)
    del hooks
    t1 = time.perf_counter()
    code = measure_code()
    if previous and previous.get("key") == k.meta["key"] and previous.get("measure_code") == code:
        record = {**previous, "run_spec": asdict(s), "resolution": c, "signature": signature(c)}
        record.pop("same_as", None)
    else:
        o = metrics.compute(k, inputs.w, inputs.cmap, inputs.setup.season)
        record = {"run_spec": asdict(s), "resolution": c, "signature": signature(c), "demand_seed": demand_seed(s.path),
                  "key": k.meta["key"], "measure_code": code, "engine_seconds": k.meta.get("engine_seconds"),
                  "run_seconds": k.meta.get("total_seconds"), "peak_memory_gb": k.meta.get("peak_memory_gb"),
                  "measure_seconds": round(time.perf_counter() - t1, 1), "metrics": o}
    _progress(s.name, time.perf_counter() - t0, k.from_cache, inputs.setup.progress_path,
              engine_seconds=k.meta.get("engine_seconds"), peak_gb=k.meta.get("peak_memory_gb"),
              measure_seconds=record.get("measure_seconds"), process_peak_gb=engine._peak_memory_gb(),
              availability=round(record["metrics"]["availability"], 3),
              season_end_leftover=round(record["metrics"]["season_end_leftover_pct"], 3))
    return k, record


def matched_hold(run, w, cmap, season: str = constants.GAME_SEASON) -> dict:
    """The share a capped arm run left in the DC, from the arm's initial allocation log (Ruling R43):
    t = 1 − Σ shipped ÷ Σ U on the game options, in units (packs × pack units), rounded to 0.001. If the
    log is not an arm's (no `arm` column) `ValueError`."""
    log = run.logs.get("initial_allocation")
    if log is None or "arm" not in log.columns:
        raise ValueError("matched hold-back: the run's initial allocation log is not an arm's")
    opt = source.game_options(w, season)
    own = log[log["arm"].to_numpy(dtype=bool) & np.isin(log["arg0"].to_numpy(), opt)]
    s = own.groupby("arg0").agg(U=("U", "first"), shipped=("value", "sum"))
    pk = np.array([pack_units(w, int(o)) for o in s.index], dtype=np.int64)
    U = int((s["U"].to_numpy(dtype=np.int64) * pk).sum())
    shipped = int((s["shipped"].to_numpy(dtype=np.int64) * pk).sum())
    if U <= 0:
        raise ValueError("matched hold-back: no U on the game options")
    raw = 1.0 - shipped / U
    t = round(raw, 3)
    if not 0.0 <= t < 1.0:
        raise ValueError(f"matched hold-back outside [0, 1): {t}")
    return {"hold": t, "raw": raw, "u_units": U, "shipped_units": shipped, "u_packs": int(s["U"].sum()),
            "shipped_packs": int(s["shipped"].sum()), "option_count": int(len(s))}


def make_choice(runs: dict, cal: dict) -> dict:
    """The best of the share block's uncapped lookalike and forecast arms (Ruling R43;
    `calibration.choice`). `cal` for the signature (not used)."""
    candidates = []
    for name, e in runs.items():
        c = e.get("resolution", {})
        if (e.get("group") == "share" and "same_as" not in e and c.get("arm") in CAPPABLE and c.get("cap") is False
                and c.get("hold") == 0.0 and not c.get("schedule") and c.get("repl") == "lumoda"):
            o = e["metrics"]
            candidates.append({"name": name, "arm": c["arm"], "cap": c["cap"], "availability": o["availability"],
                               "season_end_leftover_pct": o["season_end_leftover_pct"], "key": e["key"]})
    if sorted(a["arm"] for a in candidates) != sorted(CAPPABLE):
        raise RuntimeError(f"cannot choose the best: the share block's lookalike and forecast runs are missing "
                           f"({candidates})")
    candidates.sort(key=lambda a: CAPPABLE.index(a["arm"]))
    best = calibration.choice(candidates)
    return {"arm": best["arm"], "cap": best["cap"], "name": best["name"], "candidates": candidates,
            "threshold_pts": calibration.THRESHOLD_PTS,
            "rule": "uncapped lookalike and forecast (the same goods, Ruling R43); among those less than "
                    "threshold_pts behind the one with the highest availability, the one with the lowest "
                    "season-end leftover (lookalike on a tie)"}


def demo_map(runs: dict, cal: dict) -> dict:
    """The demo dial: share {lumoda, equal, lookalike, forecast} × `DEMO_HOLD` → run name (from the
    resolution; lookalike and forecast uncapped, Ruling R43; a missing point None). `cal` for the
    signature."""
    names = {}
    for name, e in runs.items():
        c = e.get("resolution", {})
        if c.get("path") != 0 or c.get("schedule") or c.get("repl") != "lumoda":
            continue
        arm = c.get("arm")
        if arm in CAPPABLE and c.get("cap") is not False:
            continue
        names.setdefault((arm, c.get("hold")), name)
    result = {}
    for share in ("lumoda", "equal", "lookalike", "forecast"):
        result[share] = {}
        for t in constants.DEMO_HOLD:
            if share == "lumoda":
                name = EQUIVALENCE if t == 0 else names.get(("lumoda_hold", float(t)))
            else:
                name = names.get((share, float(t)))
            result[share][f"{t:g}"] = name
    return result


def inputs_record(old: dict | None, info: dict) -> dict:
    """game.json `inputs`: this process's input information; the information of cluster arms not built
    in this process stays from the old record (running another block does not delete `inputs.cluster`;
    the report checks it against the run's identity)."""
    g = dict(info)
    cluster = {**(old or {}).get("cluster", {}), **info.get("cluster", {})}
    if cluster:
        g["cluster"] = cluster
    return g


def run_all(block: str = "all", setup: Setup | None = None, cal: dict | None = None, keep: bool = True,
            inputs: Inputs | None = None, names=None) -> dict:
    """The block's (or "all": `BLOCK_ORDER`) runs in order; name → lazy `RunRecord` (with `keep=False`
    not kept in the dictionary). The measurements into `output/game.json`, the best choice into
    `output/choice.json` (once the share block's lookalike and forecast runs are measured). With `names`
    only those runs of the blocks."""
    setup = setup or Setup()
    cal = cal if cal is not None else calibration.read()
    blocks = list(BLOCK_ORDER) if block == "all" else [block]
    for b in blocks:
        if b not in GRID:
            raise ValueError(f"the block must be one of {list(BLOCK_ORDER) + ['all']}: {b!r}")
    if names is not None:
        names = set(names)
        unknown = names - {s.name for b in blocks for s in GRID[b]}
        if unknown:
            raise ValueError(f"a run name not in the blocks: {sorted(unknown)}")
    record = read_json(setup.game_path)
    runs = record.setdefault("runs", {})
    record.update(season=setup.season, scale=setup.scale,
                  calibration={a: cal.get(a) for a in ("min_count", "forecast_parameters", "cap", "gamma",
                                                       "uncertainty_measure", "uncertainty_spearman", "tbar")},
                  uncertainty_gamma=uncertainty_gamma(cal))
    record["notes"] = {
        "best": "from the uncapped lookalike and forecast (the same goods; Ruling R43). The capped arms leave "
                "part of U in the DC; the cap's effect is in the matched block",
        "uncertainty": "the base is the uncapped best; γ was calibrated on SS24 with a capped base "
                       "(calibration.json uncertainty_base, cap; Ruling R43)",
        "matched": "matched_<arm>: the uncapped arm, t = the share share_<arm>_capped left in the DC (matched_hold)",
        "cluster": "cluster_<structure>: the share from store_clustering.cluster_share (the cluster-level lookalike "
                   "index × store scale), through OracleArm (arm name oracle in the log, level −1; the level and "
                   "the clustering identity in inputs.cluster); t = 0, uncapped. cluster_hidden is a "
                   "measurement-only arm (the hidden segment)"}
    G = inputs or Inputs(0, setup, cal)
    choice = read_json(setup.choice_path) or None
    try:                                   # with share records the choice comes from them (an old file is fixed)
        new = make_choice(runs, cal)
    except RuntimeError:
        pass
    else:
        if new != choice:
            write_json(setup.choice_path, new)
        choice = new
    every = all_run_specs()
    result, valid = {}, set()             # valid: run in this process / checked from the cache

    def run_single(s: RunSpec, group: str) -> None:
        k, e = run_one(s, G, cal, choice, runs.get(s.name))
        runs[s.name] = {**e, "group": group}       # this block's group, not the old record's
        valid.add(s.name)
        if keep:
            result[s.name] = k

    def resolved(s: RunSpec) -> RunSpec:
        """The matched hold-back's t from the source's (the capped share run) record; game.json
        `matched_hold`."""
        if s.hold_source is None:
            return s
        src = s.hold_source
        if src not in valid:
            run_single(every[src], runs.get(src, {}).get("group", "share"))
        key = runs[src]["key"]
        k = engine._read_lazy(engine._folder(setup.cache, src, key), key)
        if k is None:
            raise RuntimeError(f"{s.name}: the source run {src} is not in the cache")
        mh = matched_hold(k, G.w, G.cmap, setup.season)
        record.setdefault("matched_hold", {})[s.name] = {"source": src, "key": key, **mh}
        print(f"{s.name}: t = {mh['hold']} ({src}: {mh['shipped_units']:,} / {mh['u_units']:,} units)", flush=True)
        return replace(s, hold=mh["hold"])

    def run_list(specs, group):
        for s in specs:
            s = resolved(s)
            sig = signature(resolve(s, cal, choice))
            base = next((a for a, e in runs.items()
                         if a != s.name and e.get("signature") == sig and "same_as" not in e), None)
            if base is None:
                run_single(s, group)
            else:
                if base not in valid:          # an old record: the base itself first (from the cache)
                    run_single(resolved(every[base]), runs[base]["group"])
                runs[s.name] = {**runs[base], "group": group, "run_spec": asdict(s), "same_as": base}
                _progress(s.name, 0.0, True, setup.progress_path, same_as=base)
            record["inputs"] = inputs_record(record.get("inputs"), G.info)
            write_json(setup.game_path, record)

    for b in blocks:
        if b in NEEDS_CHOICE and choice is None:
            choice = make_choice(runs, cal)
            write_json(setup.choice_path, choice)
        if b == "cluster":
            cc = G.cluster_calibration
            record["cluster_calibration"] = {"season": cc.get("season"), "decision_day": cc.get("decision_day"),
                                             "choice": cc["choice"]}
        run_list([s for s in GRID[b] if names is None or s.name in names], b)
        if b == "share":
            try:
                choice = make_choice(runs, cal)
            except RuntimeError as e:
                print(f"the best was not chosen: {e}", flush=True)
            else:
                write_json(setup.choice_path, choice)
                print(f"best: {choice['arm']} ({choice['name']})", flush=True)
    record["choice"] = choice
    record["demo"] = demo_map(runs, cal)
    write_json(setup.game_path, record)
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv=None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="python -m initial_allocation.game")
    sub = ap.add_subparsers(dest="command")
    sub.add_parser("calibration", help="the SS24 calibration (output/calibration.json)")
    sub.add_parser("cluster_calibration",
                   help="the cluster share's SS24 calibration without runs (output/cluster_calibration.json)")
    gp = sub.add_parser("grid", help="the game grid (output/game.json, output/choice.json)")
    gp.add_argument("--block", default="all", choices=[*BLOCK_ORDER, "all"])
    gp.add_argument("--name", action="append", help="only this run (or these runs; repeatable)")
    a = ap.parse_args(argv)
    keep_awake()
    if a.command == "cluster_calibration":
        d = run_cluster_calibration()
        print(f"cluster calibration ({d['season']}, decision day {d['decision_day']}, learning "
              f"{', '.join(d['closed_seasons'])}, {d['total_seconds']:.0f} s):", flush=True)
        for s, ch in d["choice"].items():
            print(f"  {s:<6} start {ch['start']} ({' × '.join(ch['hierarchy'][0]) or 'overall'}), min_count "
                  f"{ch['min_count']}, WAPE {ch['wape']:.4f}{' (at the grid edge)' if ch['at_grid_edge'] else ''}; "
                  f"levels {ch['level']}", flush=True)
    elif a.command == "calibration":
        d = run_calibration()
        print(json.dumps({k: d[k] for k in ("min_count", "forecast_parameters", "source", "uncertainty_measure",
                                            "cap", "gamma", "uncertainty_base", "at_grid_edge",
                                            "uncertainty_spearman", "gamma_availability_range_pts",
                                            "total_seconds")},
                         ensure_ascii=False), flush=True)
    else:
        t0 = time.perf_counter()
        run_all(getattr(a, "block", "all"), keep=False, names=getattr(a, "name", None))
        print(f"grid done: {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
