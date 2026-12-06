"""The game: builds the arms on the paths, runs them (`grid`) and measures the cached runs (`measure`) (spec §4,
§5; Ruling R13, R15, R19).

    ..\\..\\.venv\\Scripts\\python -m sku_rationalisation.game grid --block path0          # path 0: lumoda + 4 arms × 2 seasons
    ..\\..\\.venv\\Scripts\\python -m sku_rationalisation.game grid --block paths --block depth --measure
    ..\\..\\.venv\\Scripts\\python -m sku_rationalisation.game measure --path 0            # only from the cache; runs nothing
    ... --scale SMALL                                                                    # output/small/

This module is on the measurement side (`simulation.RUN_EXCLUDED`; `tests/test_leak.py` `MEASURE_MODULES`):
it builds the decisions from the decision modules (`source`, `demand_transfer`, `rule`, `model`), gives the
oracle input from `referee` **as an argument**, runs with `simulation.run` and measures with `metrics`.

**The run spec** (`RunSpec`, `grid`). A run is a single game season (a Lumoda run has no season: every
option). Names: Lumoda `lumoda` / `p<p>_lumoda`; an arm `<arm>_<season>` / `p<p>_<arm>_<season>`; the depth
sweep `rule_d05_<season>`, `rule_d20_<season>` (the same path prefix). Blocks: `path0` (path 0: lumoda +
`rule`, `model`, `oracle_demand`, `oracle_share` × 2 seasons; 9), `paths` (paths 1–4 the same; 36), `depth`
(`rule` at 5% and 20%, 5 paths × 2 seasons; 20). 65 in all.

**The path** (`GamePath`). The path's Lumoda run is `simulation.run("lumoda" | "p<p>_lumoda",
multipliers=None)`. The decision's inputs (candidates, history, margin, transfer share) come from a DuckDB
connection, through the `source` door: on FULL path 0 the published English v4
(`retail_analytics.source.connect()`, `LUMODA_V4_DB`), on every other path (and on path 0 of the SMALL
world) the published form of the path's Lumoda run (`simulation.published`; it stays in
`output/published/` and is reused). `source_identity` names this source: `v4:<file fingerprint>` or
`run:<Lumoda key>`.

- **Transfer share** (`GamePath.share`): `demand_transfer.transfer_share(source.group_states(con, t),
  source.daily_sales(con, t))`, `t = source.decision_day`. The two reads take 1–3 min a season on FULL; the
  inputs and the share are kept as Parquet in `output/inputs/` per (source identity, season, code digest) (a
  restarted grid does not read them again).
- **Arms** (`GamePath.inputs`, `GamePath.decision`; spec §4):

      lumoda          multipliers None
      rule            rule.cut(candidates, RULE_DEPTH)              (the depth block: 0.05 and 0.20)
      model           Inputs(share = the path's transfer_share, demand = None) → model.multipliers(g, model.value(g))
      oracle_demand   Inputs(share = the path's transfer_share, demand = referee.true_demand(the path's Lumoda run, season))
      oracle_share    Inputs(share = referee.true_share(), demand = None)

  The `Inputs` are built once a season with `model.build_inputs(con, season, share=the path's share)`; the
  oracles are copies of it with the `share` or `demand` field changed (`dataclasses.replace`; candidates,
  history and margin do not depend on the share and the demand). Hidden input comes only from `referee`;
  the `model`'s `Inputs.demand` is None (test).
- **The decision record** (`output/decisions/<name>.json`, `<name>_value.parquet`): the multiplier map, the
  cut options, the `value` summary, the model's share, the source identity, the path's Lumoda key and the
  decision code digest (`decision_code`: the files of the decision modules and `referee`, the source of this
  module's decision methods). If all three match the decision is not computed again. The Lumoda key is needed
  separately: on FULL path 0 the source identity is the published v4's fingerprint, but `oracle_demand`'s
  demand comes from the path's Lumoda run; if the simulation code changes and Lumoda gets a new key the old
  oracle decision must count as stale (otherwise the old multiplier would be run and measured against the
  new Lumoda). The key comes from `simulation.prepare`, without running.

**An arm that cuts nothing** (Ruling R13, R19, R20). An arm with an empty multiplier map (`model`,
`oracle_share`, `oracle_demand`; the finding expected in the real data) is Lumoda itself: its run is the
path's Lumoda run (the same key, from the cache), its record `cut_count: 0`, `same_as_lumoda: True`, a
contribution gap of 0.

**Stopping** (Ruling R19, R20 narrows it; `run_grid(stop=True)`). If `rule` cuts no option the grid stops
(`Stop`). If the free disk falls below `DISK_MARGIN_GB` no new run starts (`Stop`). At the end of `measure`
the `stops` (a `rule` that cut nothing, a failed conservation) are written to `game.json` `stop`; the CLI's
exit code 3.

**Memory** (Task 2's note: two FULL worlds can stay in memory at once). After every new run
`simulation.world.cache_clear()`: the grid holds a single world at a time (the multiplied worlds belong to
their run anyway).

**Progress.** Every run spec writes a line to `output/progress.jsonl` (Initial allocation's
`game._progress`): seconds, from the cache or not, cut, key, engine seconds, the run's and the process's
peak memory, the size of the cache folder, the free disk. A restarted grid does not run the cached runs
(`simulation.run`).

**Measurement** (`measure`; runs nothing). Every run to be measured is checked first: the path's Lumoda run
is in the cache, the arm's decision record exists and is current, the key built from its multipliers is in
the cache; if one is missing `LookupError` and nothing is run. Then `game.json`:

    runs[name]    Lumoda: per season contribution, diagnosis (no cut), conservation. Arm: the cut list and
                  count, the multiplier summary, the value summary (model and oracles), contribution,
                  contribution_gap (= arm − the same path's Lumoda, the same season), diagnosis,
                  conservation, valid, increase (requested ↔ given extra initial buy; Ruling R3, R15), the
                  run's seconds and memory, the measure code
    paths[path]   the source identity, the Lumoda key, per season the transfer_error (the model's share ↔
                  referee.true_share)
    cost[label][season | "total"]   metrics.cost (the contribution gap per path; median, paths ahead) + gaps
    stop          the Ruling R19 violations

A record is not measured again if the run key, the Lumoda key, the decision code and the measure code
(`measure_code`) match (`force`). During measurement the world (`engine.world(scale)`, for the diagnosis's
MOQ excess and markdown TRY) is built once.

**Order.** Run names and arm labels sort in the Turkish edition's order (`ordering`, kind `run`); option ids
in canonical order.
"""

import argparse
import dataclasses
import functools
import gc
import hashlib
import inspect
import json
import shutil
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from initial_allocation import engine
from initial_allocation import game as ia_game
from markdown_calendar import metrics as md_metrics
from retail_analytics import source as shared_source
from retail_analytics import stock as shared_stock

from sku_rationalisation import (constants, demand_transfer, metrics, model, ordering, referee, rule, simulation,
                                 source)

OUTPUT = simulation.PACKAGE_ROOT.parent / "output"
LUMODA = "lumoda"
DECISION_ARMS = tuple(k for k in constants.ARMS if k != LUMODA)
STOPPING_ARMS = ("rule",)          # Ruling R19/R20: the grid stops if it cuts nothing (oracle_demand's zero is a finding)
BLOCKS = ("path0", "paths", "depth")
EXTRA_DEPTHS = tuple(d for d in constants.DEPTH_SWEEP if d != constants.RULE_DEPTH)
DISK_MARGIN_GB = 15.0
# MEASURE_VERSION: raised by one with every fix that changes the measurement but lies outside measure_code()
MEASURE_VERSION = 1


class Stop(RuntimeError):
    """Ruling R19/R20: the grid stops (a `rule` that cut nothing, the disk)."""


# ---------------------------------------------------------------------------
# Run spec and grid
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunSpec:
    """A run of the grid (module note). `depth` only for the `rule` sweep values (`EXTRA_DEPTHS`); the
    default depth (`RULE_DEPTH`) is None."""

    path: int
    season: str | None
    arm: str
    depth: float | None = None

    def __post_init__(self):
        if self.path not in constants.PATHS or isinstance(self.path, bool):
            raise ValueError(f"the path must be one of {constants.PATHS}: {self.path!r}")
        if self.arm not in constants.ARMS:
            raise ValueError(f"the arm must be one of {constants.ARMS}: {self.arm!r}")
        if self.arm == LUMODA:
            if self.season is not None or self.depth is not None:
                raise ValueError("a Lumoda run has no season and no depth")
        elif self.season not in constants.GAME_SEASONS:
            raise ValueError(f"an arm runs in a single game season {constants.GAME_SEASONS}: {self.season!r}")
        if self.depth is not None and (self.arm != "rule" or self.depth not in EXTRA_DEPTHS):
            raise ValueError(f"the depth only for the rule's sweep values {EXTRA_DEPTHS} (default None): "
                             f"{self.arm!r}, {self.depth!r}")

    @property
    def label(self) -> str:
        """The arm and the depth (`rule`, `rule_d05`, …): the row of the cost table."""
        return self.arm if self.depth is None else f"{self.arm}_d{round(100 * self.depth):02d}"

    @property
    def name(self) -> str:
        prefix = "" if self.path == 0 else f"p{self.path}_"
        return f"{prefix}{LUMODA}" if self.arm == LUMODA else f"{prefix}{self.label}_{self.season}"


def _path_specs(path: int) -> list[RunSpec]:
    return [RunSpec(path, None, LUMODA)] + [RunSpec(path, s, arm) for s in constants.GAME_SEASONS
                                            for arm in DECISION_ARMS]


def grid(block: str) -> list[RunSpec]:
    """The block's run specs, in run order (module note)."""
    if block == "path0":
        return _path_specs(0)
    if block == "paths":
        return [k for p in constants.PATHS if p != 0 for k in _path_specs(p)]
    if block == "depth":
        return [RunSpec(p, s, "rule", d) for p in constants.PATHS for s in constants.GAME_SEASONS
                for d in EXTRA_DEPTHS]
    raise ValueError(f"the block must be one of {BLOCKS}: {block!r}")


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Setup:
    """Where and at which scale the runs are made (FULL by default; the tests SMALL, in temporary folders)."""

    scale: str = "full"
    cache: Path = simulation.RUN_DIR
    output: Path = OUTPUT

    def __post_init__(self):
        scale = str(self.scale).lower()
        if scale not in engine.SCALES:
            raise ValueError(f"the scale must be one of {sorted(engine.SCALES)}: {self.scale!r}")
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "cache", Path(self.cache))
        object.__setattr__(self, "output", Path(self.output))

    game_path = property(lambda self: self.output / "game.json")
    progress_path = property(lambda self: self.output / "progress.jsonl")
    decisions = property(lambda self: self.output / "decisions")
    inputs = property(lambda self: self.output / "inputs")
    published = property(lambda self: self.output / "published")

    def learns_from_published_v4(self, path: int) -> bool:
        """FULL path 0 learns from the published v4; every other path (and SMALL path 0) from the published
        form of the Lumoda run."""
        return int(path) == 0 and self.scale == "full"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sha(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


def _text(path) -> str:
    return Path(path).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")


def _source_text(obj) -> str:
    return inspect.getsource(obj).replace("\r\n", "\n")


def _plain(x):
    """The form written to JSON (numpy types to Python, keys str): the record in memory is the record on
    disk."""
    if isinstance(x, dict):
        return {str(a): _plain(v) for a, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, pd.Timestamp):
        return x.date().isoformat()
    return x


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".writing")
    df.to_parquet(temp, index=False)
    temp.replace(path)


def _folder_mb(folder: Path) -> float:
    return round(sum(p.stat().st_size for p in Path(folder).rglob("*") if p.is_file()) / 1e6, 1)


def _free_disk_gb(path: Path) -> float:
    path = Path(path)
    while not path.exists():
        path = path.parent
    return round(shutil.disk_usage(path).free / 1e9, 1)


def _release() -> None:
    """Frees the in-process worlds (module note, "Memory")."""
    simulation.world.cache_clear()
    gc.collect()


# ---------------------------------------------------------------------------
# The path: source, transfer share, inputs, decisions
# ---------------------------------------------------------------------------


class GamePath:
    """A path's Lumoda run, decision source, transfer share and the arms' decisions (module note), lazy."""

    def __init__(self, path: int, setup: Setup):
        self.path, self.setup = int(path), setup
        self._share: dict[str, pd.DataFrame] = {}
        self._base: dict[str, model.Inputs] = {}
        self._candidates: dict[str, pd.DataFrame] = {}

    # --- Lumoda and the source ---------------------------------------------

    @property
    def lumoda_name(self) -> str:
        return RunSpec(self.path, None, LUMODA).name

    def lumoda_prepared(self) -> simulation.Prepared:
        return simulation.prepare(self.lumoda_name, path=self.path, multipliers=None, parameters={},
                                  scale=self.setup.scale)

    @functools.cached_property
    def lumoda_key(self) -> str:
        """The key of the path's Lumoda run (without running; in the decision record's identity)."""
        return self.lumoda_prepared().key

    @functools.cached_property
    def lumoda(self):
        """The path's Lumoda run (from the cache or run; a lazy record)."""
        k = simulation.run(self.lumoda_name, path=self.path, multipliers=None, parameters={},
                           cache=self.setup.cache, scale=self.setup.scale, lazy=True)
        if not k.from_cache:
            _release()
        return k

    @functools.cached_property
    def source_identity(self) -> str:
        if self.setup.learns_from_published_v4(self.path):
            return "v4:" + json.dumps(engine.data_fingerprint(), ensure_ascii=False)
        return f"run:{self.lumoda.meta['key']}"

    def _database(self) -> Path:
        """The published form of the path's Lumoda run (`output/published/`; built if missing)."""
        a = self.lumoda.meta["key"]
        target = self.setup.published / f"{self.lumoda.meta['name']}_{a[:20]}_published.duckdb"
        if not target.exists():
            temp = self.setup.published / f".writing_{self.lumoda_name}"
            shutil.rmtree(temp, ignore_errors=True)
            path = simulation.published(self.lumoda, temp)
            path.replace(target)
            shutil.rmtree(temp, ignore_errors=True)
            gc.collect()
        return target

    @contextmanager
    def connection(self):
        """The DuckDB connection of the decision's inputs (module note), read-only."""
        if self.setup.learns_from_published_v4(self.path):
            con = shared_source.connect()
        else:
            con = duckdb.connect(str(self._database()), read_only=True)
        try:
            yield con
        finally:
            con.close()

    # --- Transfer share ----------------------------------------------------

    def _input_path(self, season: str, kind: str, digest: str) -> Path:
        return self.setup.inputs / f"{self.lumoda_name}_{season}_{kind}_{digest[:16]}.parquet"

    def share(self, season: str) -> pd.DataFrame:
        """The path's transfer share, the `demand_transfer.transfer_share` schema (module note; cached on
        disk)."""
        if season not in self._share:
            reading = _sha([self.source_identity, season, read_code()])
            s_path = self._input_path(season, "share", _sha([reading, _text(demand_transfer.__file__)]))
            if s_path.exists():
                share = pd.read_parquet(s_path)
            else:
                e_path, d_path = (self._input_path(season, t, reading) for t in ("events", "sales"))
                if e_path.exists() and d_path.exists():
                    events, sales = pd.read_parquet(e_path), pd.read_parquet(d_path)
                else:
                    with self.connection() as con:
                        t = source.decision_day(con, season)
                        events = source.group_states(con, t)
                        sales = source.daily_sales(con, t)
                    _write_parquet(events, e_path)
                    _write_parquet(sales, d_path)
                share = demand_transfer.transfer_share(events, sales)
                del events, sales
                gc.collect()
                _write_parquet(share, s_path)
            self._share[season] = share
        return self._share[season].copy()

    # --- Inputs and decisions ----------------------------------------------

    def candidates(self, season: str) -> pd.DataFrame:
        if season in self._base:
            return self._base[season].candidates
        if season not in self._candidates:
            with self.connection() as con:
                self._candidates[season] = source.candidates(con, season)
        return self._candidates[season]

    def inputs(self, spec: RunSpec) -> model.Inputs:
        """The `Inputs` of `model` and the oracles (module note, "Arms")."""
        if spec.path != self.path or spec.arm not in ("model", "oracle_demand", "oracle_share"):
            raise ValueError(f"{spec.name}: Inputs only for this path's model and oracle arms (path {self.path})")
        if spec.season not in self._base:
            share = self.share(spec.season)
            with self.connection() as con:
                self._base[spec.season] = model.build_inputs(con, spec.season, share=share)
        g = self._base[spec.season]
        if spec.arm == "oracle_demand":
            return dataclasses.replace(g, demand=referee.true_demand(self.lumoda, spec.season))
        if spec.arm == "oracle_share":
            return dataclasses.replace(g, share=referee.true_share())
        return g

    def decision_path(self, spec: RunSpec) -> Path:
        return self.setup.decisions / f"{spec.name}.json"

    def saved_decision(self, spec: RunSpec) -> dict | None:
        """The current decision record (if the decision code, the source identity and the path's Lumoda key
        match; module note) or None. An old record without a Lumoda key is stale."""
        k = ia_game.read_json(self.decision_path(spec))
        if (k.get("decision_code") == decision_code() and k.get("source_identity") == self.source_identity
                and k.get("lumoda_key") == self.lumoda_key):
            return k
        return None

    def decision(self, spec: RunSpec) -> dict:
        """The arm's decision and its record (module note): the multiplier map (empty: an arm that cuts
        nothing), the cut options, the summaries."""
        if spec.arm == LUMODA or spec.path != self.path:
            raise ValueError(f"{spec.name}: a decision only for this path's (path {self.path}) decision arms")
        old = self.saved_decision(spec)
        if old is not None:
            return old
        t0 = time.perf_counter()
        d = share = None
        if spec.arm == "rule":
            c = rule.cut(self.candidates(spec.season), constants.RULE_DEPTH if spec.depth is None else spec.depth)
        else:
            g = self.inputs(spec)
            d = model.value(g)
            c = model.multipliers(g, d)
            share = g.share
        c = ordering.sorted_dict(c, "option_id")
        h = simulation.prepare(spec.name, path=self.path, multipliers=c, parameters={"season": spec.season},
                               scale=self.setup.scale) if c else self.lumoda_prepared()
        record = {
            "name": spec.name, "path": spec.path, "arm": spec.arm, "season": spec.season, "depth": spec.depth,
            "label": spec.label, "source_identity": self.source_identity, "lumoda_key": self.lumoda_key,
            "decision_code": decision_code(),
            "decision_seconds": round(time.perf_counter() - t0, 1),
            "multipliers": c, "cut": ordering.sort_values((o for o, v in c.items() if v == 0.0), "option_id"),
            "same_as_lumoda": not c, "key": h.key,
            "value_summary": None if d is None else value_summary(d),
            "share_source": None if share is None else ("referee" if spec.arm == "oracle_share" else "demand_transfer"),
            "share": None if share is None else share.to_dict("records"),
        }
        record.update(multiplier_summary(c))
        if d is not None:
            _write_parquet(d, self.setup.decisions / f"{spec.name}_value.parquet")
            record["value_table"] = f"decisions/{spec.name}_value.parquet"
        record = _plain(record)
        ia_game.write_json(self.decision_path(spec), record)
        return record

    def run(self, spec: RunSpec, decision: dict | None):
        """The run spec's lazy record (from the cache or run); for an arm that cuts nothing the path's Lumoda
        run."""
        if spec.arm == LUMODA or not decision["multipliers"]:
            return self.lumoda
        return simulation.run(spec.name, path=self.path, multipliers=decision["multipliers"],
                              parameters={"season": spec.season}, cache=self.setup.cache, scale=self.setup.scale,
                              lazy=True)

    def prepared(self, spec: RunSpec, decision: dict | None) -> simulation.Prepared:
        if spec.arm == LUMODA or not decision["multipliers"]:
            return self.lumoda_prepared()
        return simulation.prepare(spec.name, path=self.path, multipliers=decision["multipliers"],
                                  parameters={"season": spec.season}, scale=self.setup.scale)


def build_multipliers(spec: RunSpec, gp: GamePath | None = None, setup: Setup | None = None) -> dict[str, float] | None:
    """The arm's initial buy multiplier map: `lumoda` → None; `rule` → `rule.cut`; `model` and the oracles →
    `model.multipliers(g, model.value(g))` (an empty map: an arm that cuts nothing). On path p > 0 the inputs
    come from the published form of that path's Lumoda run (`GamePath`)."""
    if spec.arm == LUMODA:
        return None
    gp = GamePath(spec.path, setup or Setup()) if gp is None else gp
    return dict(gp.decision(spec)["multipliers"])


def value_summary(d: pd.DataFrame) -> dict:
    net = d["net"].astype(float)
    lowest = d.assign(net=net).nsmallest(5, "net")[["option_id", "net"]]
    return {"n": len(d), "cut": int(d["cut"].sum()), "net_negative": int((net < 0).sum()),
            "expected_carry": float(d["expected_carry"].sum()), "expected_cut": float(d["expected_cut"].sum()),
            "net_total": float(net.sum()), "net_min": float(net.min()), "net_median": float(net.median()),
            "net_max": float(net.max()), "lowest_net": lowest.to_dict("records")}


def multiplier_summary(c: dict) -> dict:
    v = np.array(list(c.values()), dtype=float)
    return {"cut_count": int((v == 0).sum()), "increased_count": int((v > 1).sum()),
            "largest_multiplier": float(v.max()) if (v > 1).any() else None}


# ---------------------------------------------------------------------------
# Running the grid
# ---------------------------------------------------------------------------


def _progress(setup: Setup, name: str, seconds: float, from_cache: bool, **extra) -> None:
    ia_game._progress(name, seconds, from_cache, setup.progress_path, **extra)


def run_spec(spec: RunSpec, gp: GamePath, *, stop: bool = True):
    """The run spec's decision and run (module note; the R19 stop, the disk check, freeing the world).
    Returns the lazy record."""
    t0 = time.perf_counter()
    decision = None if spec.arm == LUMODA else gp.decision(spec)
    if decision is not None and stop and spec.arm in STOPPING_ARMS and decision["cut_count"] == 0:
        _progress(gp.setup, spec.name, time.perf_counter() - t0, False, stopped="R19: cut no option")
        raise Stop(f"{spec.name}: cut no option (Ruling R19; the grid stopped)")
    h = gp.prepared(spec, decision)
    cached = simulation.in_cache(h, gp.setup.cache)
    if not cached:
        free = _free_disk_gb(gp.setup.cache)
        if free < DISK_MARGIN_GB:
            raise Stop(f"{spec.name}: free disk {free} GB < {DISK_MARGIN_GB} GB (the grid stopped)")
    k = gp.run(spec, decision)
    if not cached:
        _release()
    extra = {} if decision is None else {"cut_count": decision["cut_count"],
                                         "increased_count": decision["increased_count"],
                                         "same_as_lumoda": decision["same_as_lumoda"],
                                         "decision_seconds": decision["decision_seconds"]}
    _progress(gp.setup, spec.name, time.perf_counter() - t0, cached, key=k.meta["key"][:20], **extra,
              engine_seconds=k.meta.get("engine_seconds"), run_seconds=k.meta.get("total_seconds"),
              peak_gb=k.meta.get("peak_memory_gb"), process_peak_gb=engine._peak_memory_gb(),
              run_mb=_folder_mb(k.folder), free_disk_gb=_free_disk_gb(gp.setup.cache))
    return k


def _specs(blocks, path: int | None) -> list[RunSpec]:
    blocks = (blocks,) if isinstance(blocks, str) else tuple(blocks)
    specs = list(dict.fromkeys(k for b in blocks for k in grid(b)))
    if path is not None:
        specs = [k for k in specs if k.path == int(path)]
    return specs


def run_grid(blocks, setup: Setup | None = None, *, path: int | None = None, stop: bool = True) -> None:
    """Runs the blocks' run specs in order (the cached ones are not run; module note)."""
    setup = Setup() if setup is None else setup
    gp = None
    for spec in _specs(blocks, path):
        if gp is None or gp.path != spec.path:
            gp = None
            gc.collect()
            gp = GamePath(spec.path, setup)
        run_spec(spec, gp, stop=stop)


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


def lumoda_measure(lum, season: str, w) -> dict:
    """A season of the Lumoda run: contribution, diagnosis (no cut), conservation."""
    c = metrics.contribution(lum, season)
    return {"contribution": c, "diagnosis": metrics.diagnosis(lum, lum, [], season, w=w, contribution_k=c),
            "conservation": metrics.conservation(lum, lum, [], season, contribution_k=c)}


def arm_measure(k, lum, decision: dict, season: str, w, lum_season: dict) -> dict:
    """The arm run's measurement (module note); for an arm that cuts nothing Lumoda's."""
    if decision["same_as_lumoda"]:
        o = {a: lum_season[a] for a in ("contribution", "diagnosis", "conservation")}
        o["increase"] = metrics.increase(lum, lum, {}, season)
    else:
        c = metrics.contribution(k, season)
        o = {"contribution": c,
             "diagnosis": metrics.diagnosis(k, lum, decision["cut"], season, w=w, contribution_k=c),
             "conservation": metrics.conservation(k, lum, decision["cut"], season, contribution_k=c),
             "increase": metrics.increase(k, lum, decision["multipliers"], season)}
    o["contribution_gap"] = float(o["contribution"]["contribution"] - lum_season["contribution"]["contribution"])
    o["valid"] = all(bool(v) for v in o["conservation"].values())
    return o


def cost_table(runs: dict) -> dict:
    """`cost[label][season | "total"]`: `metrics.cost` and the gaps from the contribution gap per path. The
    total over the paths with both seasons measured."""
    gaps: dict = {}
    for r in runs.values():
        if r.get("arm") in (None, LUMODA) or "contribution_gap" not in r:
            continue
        gaps.setdefault(r["label"], {}).setdefault(r["season"], {})[int(r["path"])] = float(r["contribution_gap"])
    result = {}
    for label in ordering.sort_values(gaps, "run"):
        by_season = gaps[label]
        b = {s: {**metrics.cost(f), "gaps": {str(p): v for p, v in sorted(f.items())}}
             for s, f in sorted(by_season.items())}
        common = set.intersection(*(set(by_season.get(s, {})) for s in constants.GAME_SEASONS))
        if common:
            t = {p: sum(by_season[s][p] for s in constants.GAME_SEASONS) for p in sorted(common)}
            b["total"] = {**metrics.cost(t), "gaps": {str(p): v for p, v in t.items()}}
        result[label] = b
    return result


def stops(record: dict) -> list[str]:
    """The Ruling R19/R20 violations: a `rule` that cut nothing (`STOPPING_ARMS`), a failed conservation."""
    result = []
    runs = record.get("runs", {})
    for name in ordering.sort_values(runs, "run"):
        r = runs[name]
        if r.get("arm") in STOPPING_ARMS and r.get("cut_count") == 0:
            result.append(f"{name}: cut no option")
        conservations = {s: v.get("conservation", {}) for s, v in r.get("seasons", {}).items()} if "seasons" in r \
            else {r.get("season"): r.get("conservation", {})}
        for s, c in conservations.items():
            failed = sorted(a for a, v in c.items() if not v)
            if failed:
                result.append(f"{name} ({s}): conservation failed {failed}")
    return result


def _current(previous: dict | None, **fields) -> bool:
    return bool(previous) and all(previous.get(a) == v for a, v in fields.items())


def measure(setup: Setup | None = None, *, path: int | None = None, blocks=BLOCKS, force: bool = False) -> dict:
    """Measures the cached runs, writes `game.json` (module note). Runs nothing: a missing run `LookupError`."""
    setup = Setup() if setup is None else setup
    wanted = _specs(blocks, path)
    path_order = list(dict.fromkeys(k.path for k in wanted))
    specs = [k for p in path_order for k in [RunSpec(p, None, LUMODA)] + [x for x in wanted
                                                                         if x.path == p and x.arm != LUMODA]]
    # 1. The check: is everything in the cache (nothing is run)
    gps = {p: GamePath(p, setup) for p in path_order}
    decisions = {}
    for spec in specs:
        gp = gps[spec.path]
        if not simulation.in_cache(gp.lumoda_prepared(), setup.cache):
            raise LookupError(f"{gp.lumoda_name}: the Lumoda run is not in the cache (measure runs nothing)")
        if spec.arm == LUMODA:
            continue
        decision = gp.saved_decision(spec)
        if decision is None:
            raise LookupError(f"{spec.name}: no current decision record ({gp.decision_path(spec)}; grid first)")
        if not simulation.in_cache(gp.prepared(spec, decision), setup.cache):
            raise LookupError(f"{spec.name}: the run is not in the cache (measure runs nothing; grid first)")
        decisions[spec.name] = decision

    # 2. Measurement
    record = ia_game.read_json(setup.game_path)
    if record.get("scale", setup.scale) != setup.scale:
        raise ValueError(f"{setup.game_path} is at the {record['scale']} scale; this measurement {setup.scale}")
    record["scale"] = setup.scale
    runs, paths = record.setdefault("runs", {}), record.setdefault("paths", {})
    code = measure_code()
    w = None
    for spec in specs:
        t0 = time.perf_counter()
        gp = gps[spec.path]
        lum = gp.lumoda
        la = lum.meta["key"]
        previous = None if force else runs.get(spec.name)
        if spec.arm == LUMODA:
            if _current(previous, key=la, measure_code=code):
                continue
            w = engine.world(setup.scale) if w is None else w
            runs[spec.name] = _plain({
                "name": spec.name, "path": spec.path, "arm": LUMODA, "key": la, "measure_code": code,
                "source_identity": gp.source_identity, "demand_seed": lum.meta.get("demand_seed"),
                "engine_seconds": lum.meta.get("engine_seconds"), "run_seconds": lum.meta.get("total_seconds"),
                "peak_memory_gb": lum.meta.get("peak_memory_gb"), "run_mb": _folder_mb(lum.folder),
                "seasons": {s: lumoda_measure(lum, s, w) for s in constants.GAME_SEASONS},
                "measure_seconds": round(time.perf_counter() - t0, 1)})
        else:
            decision = decisions[spec.name]
            k = gp.run(spec, decision)
            if _current(previous, key=k.meta["key"], lumoda_key=la, measure_code=code,
                        decision_code=decision["decision_code"]):
                continue
            w = engine.world(setup.scale) if w is None else w
            lum_season = runs[gp.lumoda_name]["seasons"][spec.season]
            o = arm_measure(k, lum, decision, spec.season, w, lum_season)
            runs[spec.name] = _plain({
                "name": spec.name, "path": spec.path, "arm": spec.arm, "season": spec.season, "depth": spec.depth,
                "label": spec.label, "key": k.meta["key"], "lumoda_key": la,
                "same_as_lumoda": bool(decision["same_as_lumoda"] and k.meta["key"] == la),
                "decision_code": decision["decision_code"], "measure_code": code,
                "source_identity": decision["source_identity"],
                "cut_count": decision["cut_count"], "cut": decision["cut"], "increased_count": decision["increased_count"],
                "largest_multiplier": decision["largest_multiplier"], "value_summary": decision["value_summary"],
                "value_table": decision.get("value_table"), **o,
                "engine_seconds": k.meta.get("engine_seconds"), "run_seconds": k.meta.get("total_seconds"),
                "peak_memory_gb": k.meta.get("peak_memory_gb"), "run_mb": _folder_mb(k.folder),
                "measure_seconds": round(time.perf_counter() - t0, 1)})
            del k
        r = runs[spec.name]
        _progress(setup, f"measure_{spec.name}", time.perf_counter() - t0, True, measure=True,
                  contribution_gap=r.get("contribution_gap"), valid=r.get("valid"),
                  process_peak_gb=engine._peak_memory_gb())
        paths[str(spec.path)] = path_record(gps[spec.path])
        record["cost"] = cost_table(runs)
        record["stop"] = stops(record)
        ia_game.write_json(setup.game_path, record)
    for p in path_order:
        paths[str(p)] = path_record(gps[p])
    record["cost"] = cost_table(runs)
    record["stop"] = stops(record)
    ia_game.write_json(setup.game_path, record)
    del w
    gc.collect()
    return record


def path_record(gp: GamePath) -> dict:
    """`game.json` `paths[path]`: the source, the Lumoda run, per season the transfer error (the model's share
    ↔ the truth)."""
    b = {"path": gp.path, "source_identity": gp.source_identity, "lumoda": gp.lumoda.folder.name,
         "lumoda_key": gp.lumoda.meta["key"], "demand_seed": gp.lumoda.meta.get("demand_seed"),
         "transfer_error": {}}
    for s in constants.GAME_SEASONS:
        k = gp.saved_decision(RunSpec(gp.path, s, "model"))
        if k is not None and k.get("share"):
            h = metrics.transfer_error(pd.DataFrame(k["share"]), referee.true_share())
            b["transfer_error"][s] = _plain(h.to_dict("records"))
    return b


# ---------------------------------------------------------------------------
# Code digests
# ---------------------------------------------------------------------------


@functools.cache
def read_code() -> str:
    """The reading code of the transfer inputs (`group_states`, `daily_sales`): `source`, `constants`,
    `ordering` and the shared modules it reads through."""
    return _sha({Path(m.__file__).name: _text(m.__file__)
                 for m in (source, constants, ordering, shared_source, shared_stock)})


@functools.cache
def decision_code() -> str:
    """The decision's code: the decision modules, `referee` (the oracle inputs), the shared reading and this
    module's decision methods."""
    m = {Path(x.__file__).name: _text(x.__file__) for x in (constants, source, ordering, demand_transfer, rule,
                                                            model, referee, shared_source, shared_stock)}
    for name in ("inputs", "decision", "share", "candidates", "connection", "_database"):
        m[f"GamePath.{name}"] = _source_text(getattr(GamePath, name))
    return _sha(m)


@functools.cache
def measure_code() -> str:
    """The measurement's code: `metrics`, `referee`, the Markdown calendar's markdown TRY measure, this
    module's measurement functions, `MEASURE_VERSION`."""
    m = {f"{Path(x.__file__).parent.name}/{Path(x.__file__).name}": _text(x.__file__)
         for x in (metrics, referee, md_metrics)}
    for f in (lumoda_measure, arm_measure):
        m[f.__name__] = _source_text(f)
    m["version"] = MEASURE_VERSION
    return _sha(m)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _setup(scale: str) -> Setup:
    scale = scale.lower()
    return Setup(scale=scale, output=OUTPUT if scale == "full" else OUTPUT / "small")


def argument_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m sku_rationalisation.game")
    sub = ap.add_subparsers(dest="command", required=True)
    g = sub.add_parser("grid", help="run the blocks (output/progress.jsonl); the cached ones are not run")
    g.add_argument("--block", action="append", required=True, choices=BLOCKS, help="repeatable")
    g.add_argument("--path", type=int, default=None, help="only this path")
    g.add_argument("--measure", action="store_true", help="measure when done (the same blocks and path)")
    g.add_argument("--no-stop", action="store_true", help="turn off the Ruling R19 stop (trials only)")
    m = sub.add_parser("measure", help="measure the cached runs (runs nothing); output/game.json")
    m.add_argument("--path", type=int, default=None, help="only this path")
    m.add_argument("--block", action="append", choices=BLOCKS, help="only this block (these blocks)")
    m.add_argument("--force", action="store_true", help="measure again even if the record is current")
    for p in (g, m):
        p.add_argument("--scale", default="FULL", type=str.upper, choices=["FULL", "SMALL"])
    return ap


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    a = argument_parser().parse_args(argv)
    ia_game.keep_awake()
    t0 = time.perf_counter()
    setup = _setup(a.scale)
    try:
        if a.command == "grid":
            run_grid(a.block, setup, path=a.path, stop=not a.no_stop)
        if a.command == "measure" or getattr(a, "measure", False):
            record = measure(setup, path=a.path, blocks=a.block or BLOCKS, force=getattr(a, "force", False))
            if record["stop"]:
                print("STOP (Ruling R19):\n  " + "\n  ".join(record["stop"]), flush=True)
                return 3
    except Stop as e:
        print(f"STOP: {e}", flush=True)
        return 3
    print(f"{a.command} done: {time.perf_counter() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
