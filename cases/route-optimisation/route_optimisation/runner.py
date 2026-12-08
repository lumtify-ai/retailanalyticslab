"""Runner: the plan and measurement cache, the process pool, the calibration setup and the run blocks.

    cd cases/route-optimisation
    ..\\..\\.venv\\Scripts\\python -m route_optimisation.runner calibrate headline all157 curve exact measure

Rule B (owner, 2026-12-04): the English edition makes no full run of this case; its numbers are the Turkish
full run's. The runner is ported so the case runs in English, block for block, if the owner decides to.

Blocks (in this order; none rebuilds what is in the cache, a killed run goes on where it stopped):

- `calibrate`: the 2023 Mondays (52), path 0. The calibrated arms (K2–K5) with every setting of the grid,
  K0 and K1 with `Settings()`; `calibration.calibrate` → `output/calibration.json`.
- `headline`: the 2024–2025 Mondays (105), every arm with its calibration setting, paths 0–4.
- `all157`: the 157 Mondays, the same settings, paths 0–4 (a secondary line in the report).
- `curve`: K5, the calibration setting with every value of `GRID_MARGIN_MIN` as its safety margin, headline,
  paths 0–4 (spec §5.3; no point picks the headline).
- `exact`: distance to optimum (Task 7, R24: safety margin 0) → `output/exact.json`.
- `measure`: no arm runs; it measures the cached plans, builds the scene, the facts of articles 2–5
  (`story.costs`, `story.window`, `story.consolidation`, `story.vehicle`) and the demo → `output/run.json`.
  A plan not in the cache is an error.

If any measurement has a capacity or driver breach, or a calibrated arm does not pass calibration, the run stops
(exit 3; Ruling R33).

**Cache.** A plan is per day: `output/plans/<plan key>/{arm}_{settings.identity}_{YYYYMMDD}.parquet`. The plan
key is the code identity of the arm modules (`constants.ARM_MODULES`) and of the generator's rule constants
(`engine.rules_source`) with the data identity (`engine.data_identity`: the sha256 of the Turkish build's
`meta.json`); a day set's plan is the union of the day plans (the arms plan the days apart). Every plan passes
`plan_check.check_plan` before it is written; the file is written under a temporary name and moved into place (no
half file is left). A measurement is `output/measurements/{sha}_p{path}.json`: sha of the plan's content, the
day set, the measurement code identity and the data identity. Every plan measured is counted late against
Lumoda's (K0) measurement on the same days and path (`measure.measure_late`).

**Pool.** Plans are built with a `ProcessPoolExecutor` (processes only: `exact.solve_exact` changes the working
folder); each worker gets the layer's tables once. The log (`output/run.log`) writes block start and end,
progress, time and peak memory.
"""

from __future__ import annotations

import argparse
import ctypes
import dataclasses
import hashlib
import inspect
import json
import os
import sys
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from . import arms, calibration, engine, exact, inputs, measure, ordering, plan_check, story
from . import constants as c
from .settings import Settings

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"
WORKERS = 10
BLOCKS = ("calibrate", "headline", "all157", "curve", "exact", "measure")
# The layer tables the runner reads: the route measurement core, Lumoda's plan and the published actuals
# (conservation). The other tables (picking, returns; ~3.5 GB) are not read.
READ = (*c.ROUTE_TABLES, "lumoda_route", "lumoda_route_stop", "lumoda_route_cost")


class Stop(RuntimeError):
    """Ruling R33: a breach or an arm that does not pass calibration; the run stops, the controller decides."""


# ---------------------------------------------------------------------------
# Identities
# ---------------------------------------------------------------------------


def _sha(*parts: str | bytes) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else p.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def _source(module) -> bytes:
    return Path(inspect.getsourcefile(module)).read_bytes().replace(b"\r\n", b"\n")


def arm_code_identity() -> str:
    """The source identity of the arm modules and the published rule constants (enters the plan key)."""
    import importlib
    modules = [importlib.import_module(f"route_optimisation.{m}") for m in sorted(c.ARM_MODULES)]
    return _sha(*(_source(m) for m in modules), engine.rules_source())


def measurement_code_identity() -> str:
    """The measurement's source identity: `measure`, the engine and its adapter, and `measurement_summary`
    (enters the measurement key)."""
    return _sha(_source(measure), *engine.measurement_sources(), inspect.getsource(measurement_summary))


def calibration_code_identity() -> str:
    """The source identity of calibration's choice rule (`calibration.py`): enters calibration.json and the
    run's keys, not the plan key (the plans do not depend on the choice rule)."""
    return _sha(_source(calibration))


def exact_code_identity() -> str:
    """The identity of the code that builds exact.json: `exact` (the sample rule, the model) and `block_exact`
    (the counts of the pool and of R29's filter); enters exact.json, `measure` checks it."""
    return _sha(_source(exact), inspect.getsource(block_exact))


def run_code_identity() -> str:
    """The identity of the code that writes `run.json`: the runner and the story (the report checks freshness)."""
    return _sha(*(_source(m) for m in (sys.modules[__name__], story)))


def keys(data_identity: str | None = None) -> dict:
    """The run's freshness keys (the report compares them with today's values)."""
    v = data_identity if data_identity is not None else engine.data_identity()
    return {"arm_code": arm_code_identity(), "measurement_code": measurement_code_identity(),
            "run_code": run_code_identity(), "calibration_code": calibration_code_identity(), "data": v}


def day_id(day) -> str:
    return f"{pd.Timestamp(day):%Y%m%d}"


def _days(days) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(sorted(set(pd.DatetimeIndex(pd.to_datetime(list(days))).normalize())), name="date")


def route_data(en_dir: Path = engine.EN_LAYER, tr_dir: Path = engine.TR_LAYER) -> engine.LogisticsData:
    """The published layer's `READ` tables and the engine's route tables (`engine.read`)."""
    return engine.read(READ, en_dir, tr_dir)


def day_sets(data) -> dict[str, pd.DatetimeIndex]:
    mondays = inputs.mondays(data)
    cal, head = inputs.split_days(mondays)
    return {"calibration": cal, "headline": head, "all": mondays}


# ---------------------------------------------------------------------------
# Memory and log
# ---------------------------------------------------------------------------


class _Memory(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def peak_memory_mb() -> float:
    """The process's peak working set (MB); outside Windows `ru_maxrss`."""
    if os.name != "nt":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Memory), ctypes.c_ulong]
    b = _Memory()
    b.cb = ctypes.sizeof(_Memory)
    if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(b), b.cb):
        return float("nan")
    return b.PeakWorkingSetSize / 2**20


class Log:
    """Time-stamped lines; also to a file if given (line by line, at once)."""

    def __init__(self, file: Path | None = None):
        self.file = Path(file) if file else None
        if self.file:
            self.file.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, text: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
        print(line, flush=True)
        if self.file:
            with open(self.file, "a", encoding="utf-8") as f:
                f.write(line + "\n")


def _quiet(_: str) -> None:
    pass


# ---------------------------------------------------------------------------
# The plan job (runs in a worker process too)
# ---------------------------------------------------------------------------

_WORKER_DATA: engine.LogisticsData | None = None


def _start_worker(data: engine.LogisticsData) -> None:
    global _WORKER_DATA
    _WORKER_DATA = data


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _write_json_atomic(content: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(content, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8")
    os.replace(tmp, path)


def _json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (pd.Timestamp,)):
        return str(x.date()) if x == x.normalize() else str(x)
    raise TypeError(f"cannot write to JSON: {type(x)}")


def build_plan(arm: arms.Arm, settings: Settings, day, data) -> pd.DataFrame:
    """The arm's one-day plan, checked (if invalid, `plan_check.InvalidPlan`)."""
    g = inputs.arm_input(data, [day])
    p = arm.plan(g, settings)
    plan_check.check_plan(p, g)
    return p.reset_index(drop=True)


def _plan_job(arm: arms.Arm, settings: Settings, day, path: str) -> tuple[float, float]:
    start = time.perf_counter()
    _write_parquet_atomic(build_plan(arm, settings, day, _WORKER_DATA), Path(path))
    return time.perf_counter() - start, peak_memory_mb()


# ---------------------------------------------------------------------------
# Measurement summary
# ---------------------------------------------------------------------------


def measurement_summary(o, data, day_count: int) -> dict:
    """Everything the measurement reports: the layer's `summary` (`late`, `late_routed`, `pushed` included),
    stops per trip, the TRY lines (trip charge, hire premium, km, driver hours), the binding dimension (the
    trip's fullest dimension; counts and total load ÷ total capacity) and the day count."""
    a = data.tables["vehicle_type"].set_index("vehicle_type")
    sf = o.trips
    vt = sf.vehicle_type
    trip_cost = vt.map(a.cost_per_trip_try).to_numpy(float)
    hired = sf.is_hired.to_numpy(bool)
    cap = {"pallets": vt.map(a.pallets).to_numpy(float), "volume": vt.map(a.volume_m3).to_numpy(float) * 1000,
           "weight": vt.map(a.payload_kg).to_numpy(float)}
    load = {"pallets": sf.pallets.to_numpy(float), "volume": sf.volume_dm3.to_numpy(float),
            "weight": sf.weight_kg.to_numpy(float)}
    d = {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in o.summary.items()}
    d.update(
        days=int(day_count),
        stop_rows=int(len(o.stops)),
        trips_2_stops=int((sf.stops >= 2).sum()),
        trips_3_stops=int((sf.stops >= 3).sum()),
        cost_trip_charge_try=float((trip_cost * np.where(hired, engine.HIRE_PREMIUM, 1.0)).sum()),
        cost_hire_premium_try=float((trip_cost * (engine.HIRE_PREMIUM - 1.0) * hired).sum()),
        cost_km_try=float((sf.km.to_numpy(float) * vt.map(a.cost_per_km_try).to_numpy(float)).sum()),
        cost_driver_try=float((sf.duration_min.to_numpy(float) / 60
                               * vt.map(a.driver_cost_per_hour_try).to_numpy(float)).sum()),
    )
    if len(sf):
        ratio = pd.DataFrame({b: load[b] / cap[b] for b in cap})
        binding = ratio.idxmax(axis=1).value_counts()
        for b in cap:
            d[f"binding_{b}"] = int(binding.get(b, 0))
            d[f"fill_{b}"] = float(load[b].sum() / cap[b].sum())
    else:
        for b in cap:
            d[f"binding_{b}"] = 0
            d[f"fill_{b}"] = float("nan")
    return d


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class CachedArm:
    """An `Arm` that plans from the runner's cache (calibration sees this): `plan(g, settings)` is the cached
    (if missing, built and checked) plan of `g.days`."""

    def __init__(self, arm: arms.Arm, runner: Runner):
        self.arm, self.runner = arm, runner
        self.name, self.calibrated = arm.name, arm.calibrated

    def grid(self) -> list[Settings]:
        return self.arm.grid()

    def plan(self, g, settings: Settings) -> pd.DataFrame:
        return self.runner.plan(self.arm, settings, g.days)


class Runner:
    """The plan and measurement cache (module note). If `data_identity` is not given, the sha256 of the
    Turkish build's `meta.json`; `workers` ≤ 1 runs without a pool."""

    def __init__(self, data, folder: Path = OUTPUT, data_identity: str | None = None, workers: int = WORKERS,
                 log=None):
        self.data = data
        self.folder = Path(folder)
        self.data_identity = data_identity if data_identity is not None else engine.data_identity()
        self.workers = workers
        self.log = log or _quiet
        self.plan_key = _sha(arm_code_identity(), self.data_identity)[:16]
        # Lumoda's reference plan (`k0_lumoda`, `arm_input`) is built from the arm code: it is in the key too
        self.measurement_key = _sha(measurement_code_identity(), arm_code_identity(), self.data_identity)[:16]
        self._lumoda: dict = {}
        self._plans: dict = {}
        self.peak_mb = 0.0

    # --- plans ---

    def plan_path(self, arm_name: str, settings: Settings, day) -> Path:
        return self.folder / "plans" / self.plan_key / f"{arm_name}_{settings.identity}_{day_id(day)}.parquet"

    def prepare(self, jobs: Iterable[tuple[arms.Arm, Settings, pd.Timestamp]], block: str = "") -> int:
        """Builds the (arm, settings, day) plans not in the cache (with the pool); the number of jobs built."""
        missing, seen = [], set()
        for arm, settings, day in jobs:
            y = self.plan_path(arm.name, settings, day)
            if y not in seen and not y.exists():
                seen.add(y)
                missing.append((arm, settings, pd.Timestamp(day), y))
        if not missing:
            return 0
        missing[0][3].parent.mkdir(parents=True, exist_ok=True)
        # long jobs first (K5, a large margin): the pool's end should not wait idle
        rank = {k: i for i, k in enumerate(c.ARM_ORDER)}
        missing.sort(key=lambda x: (-rank.get(x[0].name, -1), -x[1].margin_min, x[2]))
        start, n, total_s = time.time(), len(missing), 0.0
        self.log(f"[{block}] plan: {n} jobs ({self.workers} workers)")
        if self.workers <= 1:
            _start_worker(self.data)
            for arm, settings, day, y in missing:
                sec, mb = _plan_job(arm, settings, day, str(y))
                total_s += sec
                self.peak_mb = max(self.peak_mb, mb)
            self.log(f"[{block}] plans done: {n} jobs, {total_s:.0f} s CPU, {time.time() - start:.0f} s")
            return n
        last = time.time()
        with ProcessPoolExecutor(max_workers=self.workers, initializer=_start_worker, initargs=(self.data,)) as h:
            futures = {h.submit(_plan_job, arm, settings, day, str(y)): (arm.name, settings.margin_min, day)
                       for arm, settings, day, y in missing}
            for i, f in enumerate(as_completed(futures), 1):
                sec, mb = f.result()
                total_s += sec
                self.peak_mb = max(self.peak_mb, mb)
                if time.time() - last > 120 or i == n:
                    last = time.time()
                    elapsed = time.time() - start
                    left = elapsed / i * (n - i)
                    name, margin, day = futures[f]
                    self.log(f"[{block}] {i}/{n} plans ({name} m={margin} {day:%Y-%m-%d} {sec:.0f} s); elapsed "
                             f"{elapsed / 60:.1f} min, left ~{left / 60:.0f} min; CPU {total_s / 3600:.2f} h; "
                             f"worker peak memory {self.peak_mb:.0f} MB")
        self.log(f"[{block}] plans done: {n} jobs, {total_s / 3600:.2f} h CPU, {(time.time() - start) / 60:.1f} min")
        return n

    def plan(self, arm: arms.Arm, settings: Settings, days, build: bool = True) -> pd.DataFrame:
        """The plan of `days`: the union of the day plans, in (date, route_no, sequence, delivery_id) order. A
        missing day is built if `build`, otherwise `FileNotFoundError`."""
        g = _days(days)
        key = (arm.name, settings.identity, tuple(g))
        if key in self._plans:
            return self._plans[key].copy()
        if build:
            self.prepare([(arm, settings, d) for d in g])
        paths = [self.plan_path(arm.name, settings, d) for d in g]
        missing = [y.name for y in paths if not y.exists()]
        if missing:
            raise FileNotFoundError(f"plans not in the cache ({len(missing)}): {missing[:3]}")
        p = pd.concat([pd.read_parquet(y) for y in paths], ignore_index=True)
        p = p.sort_values(list(arms.PLAN_ORDER), kind="stable").reset_index(drop=True)
        self._plans[key] = p
        return p.copy()

    # --- measurements ---

    def lumoda_measurement(self, days, path: int) -> engine.RouteMeasurement:
        """Lumoda's (K0) plan of `days` measured on `path` (in memory)."""
        g = _days(days)
        key = (tuple(g), int(path))
        if key not in self._lumoda:
            p = arms.k0_lumoda(inputs.arm_input(self.data, g))
            self._lumoda[key] = engine.measure_routes(p, self.data, int(path))
        return self._lumoda[key]

    def measure(self, arm: arms.Arm, settings: Settings, days, path: int, build: bool = True) -> dict:
        """The plan measured on `path` (`measurement_summary`), cached. Lumoda's measurement covers every day
        of the plan: a plan carrying a day outside `days` is a `ValueError`."""
        g = _days(days)
        p = self.plan(arm, settings, g, build=build)
        outside = set(pd.to_datetime(p.date).dt.normalize()) - set(g)
        if outside:
            raise ValueError(f"the plan carries days outside those measured: {sorted(outside)[:3]}")
        sha = _sha(self.measurement_key, ",".join(map(day_id, g)),
                   p.to_csv(index=False, float_format="%.17g"))[:20]
        y = self.folder / "measurements" / f"{sha}_p{int(path)}.json"
        if y.exists():
            return json.loads(y.read_text(encoding="utf-8"))
        o = measure.measure_late(p, self.data, int(path), self.lumoda_measurement(g, path))
        d = measurement_summary(o, self.data, int(pd.to_datetime(p.date).dt.normalize().nunique()))
        _write_json_atomic(d, y)
        return d

    def on_paths(self, arm: arms.Arm, settings: Settings, days, paths: Sequence[int] = c.PATHS,
                 build: bool = True) -> dict[int, dict]:
        return {int(y): self.measure(arm, settings, days, y, build=build) for y in paths}


# ---------------------------------------------------------------------------
# Calibration setup
# ---------------------------------------------------------------------------


def calibration_setup(data, calibration_days) -> calibration.CalibrationSetup:
    """The calibration setup: the input only `calibration_days`; the measurer bound to path 0, a plan carrying
    a date outside `calibration_days` is a `ValueError`; `lumoda_late0` K0's late count with the same measurer.
    If `calibration_days` are not 2023 Mondays: `ValueError`."""
    g = _days(calibration_days)
    cal, head = inputs.split_days(g)  # not a Monday or a year out of scope: ValueError
    if len(head) or not len(cal):
        raise ValueError(f"the calibration days are the {c.CALIBRATION_YEAR} Mondays only; given: "
                         f"{[str(d.date()) for d in head[:3]] or 'none'}")
    cg = inputs.arm_input(data, cal)
    lumoda = engine.measure_routes(arms.k0_lumoda(cg), data, 0)
    allowed = set(cal)

    def measure0(plan: pd.DataFrame):
        outside = sorted(set(pd.to_datetime(plan.date).dt.normalize()) - allowed)
        if outside:
            raise ValueError(f"the calibration measurer measures the calibration days only: "
                             f"{[str(d.date()) for d in outside[:3]]}")
        return measure.measure_late(plan, data, 0, lumoda)

    return calibration.CalibrationSetup(inputs=cg, measure0=measure0,
                                        lumoda_late0=measure.late_count(lumoda, lumoda))


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------


def _settings_json(a: Settings) -> dict:
    return {**dataclasses.asdict(a), "identity": a.identity}


def _settings(d: dict) -> Settings:
    return Settings(**{f.name: d[f.name] for f in dataclasses.fields(Settings)})


def _with_breaches(name: str, measurements: dict) -> list[str]:
    return [f"{name} path {y}: capacity {o['capacity_breaches']}, driver {o['driver_breaches']}"
            for y, o in measurements.items() if o["capacity_breaches"] or o["driver_breaches"]]


def block_calibrate(k: Runner, days: dict) -> dict:
    cal = days["calibration"]
    k.prepare([(arm, a, d) for arm in arms.ARMS.values() for a in arm.grid() for d in cal], "calibrate")
    setup = calibration_setup(k.data, cal)
    result, stop = {}, []
    for name, arm in arms.ARMS.items():
        r = calibration.calibrate(CachedArm(arm, k), setup)
        result[name] = {"calibrated": arm.calibrated, "settings": _settings_json(r.settings), "passed": r.passed,
                        "table": r.table.to_dict("records")}
        breach = r.table[(r.table.capacity_breaches > 0) | (r.table.driver_breaches > 0)]
        stop += [f"{name} m={x.margin_min}: capacity {x.capacity_breaches}, driver {x.driver_breaches}"
                 for x in breach.itertuples()]
        if arm.calibrated and not r.passed:
            best = r.table.loc[r.table.late.idxmin()]
            stop.append(f"{name} did not pass calibration: fewest lates {best.late} (m={best.margin_min}), "
                        f"Lumoda {setup.lumoda_late0}")
        k.log(f"[calibrate] {name}: m={r.settings.margin_min}, passed={r.passed}, "
              f"late {int(r.table.loc[r.table.identity == r.settings.identity, 'late'].iloc[0])} "
              f"/ Lumoda {setup.lumoda_late0}")
    _write_json_atomic({"key": k.plan_key, "calibration_code": calibration_code_identity(),
                        "measurement_code": measurement_code_identity(),
                        "days": [day_id(d) for d in cal],
                        "lumoda_late0": int(setup.lumoda_late0), "arms": result}, k.folder / "calibration.json")
    if stop:
        raise Stop("calibrate: " + "; ".join(stop))
    return result


def calibration_json(k: Runner) -> dict:
    """A fresh calibration.json: the plan key, the choice rule's code and the measurement code are today's
    (the margin choice rests on the measurement; when the measurement code changes `calibrate` runs again, the
    plans from the cache)."""
    y = k.folder / "calibration.json"
    if not y.exists():
        raise FileNotFoundError(f"{y} missing: run the `calibrate` block first")
    d = json.loads(y.read_text(encoding="utf-8"))
    if d["key"] != k.plan_key:
        raise ValueError(f"{y} was written with other code or data (key {d['key']} ≠ {k.plan_key})")
    if d.get("calibration_code") != calibration_code_identity():
        raise ValueError(f"{y} was written with another calibration rule (calibration.py changed): run `calibrate`")
    if d.get("measurement_code") != measurement_code_identity():
        raise ValueError(f"{y} was written with other measurement code (the measurement changed): run `calibrate`")
    return d


def calibration_settings(k: Runner) -> dict[str, Settings]:
    return {name: _settings(x["settings"]) for name, x in calibration_json(k)["arms"].items()}


def curve_settings(k5: Settings) -> list[Settings]:
    """The points of the curve: K5's calibration setting with every value of the grid as its safety margin."""
    return [dataclasses.replace(k5, margin_min=x) for x in c.GRID_MARGIN_MIN]


def _measure_arms(k: Runner, block: str, settings: dict[str, Settings], days: pd.DatetimeIndex,
                  build: bool = True) -> dict:
    k.prepare([(arms.ARMS[name], a, d) for name, a in settings.items() for d in days], block)
    result, stop = {}, []
    for name, a in settings.items():
        o = k.on_paths(arms.ARMS[name], a, days, build=build)
        result[name] = o
        stop += _with_breaches(f"{name} m={a.margin_min}", o)
    k.log(f"[{block}] measured: {len(settings)} plans × {len(c.PATHS)} paths")
    if stop:
        raise Stop(f"{block}: " + "; ".join(stop))
    return result


def block_headline(k: Runner, days: dict, build: bool = True) -> dict:
    return _measure_arms(k, "headline", calibration_settings(k), days["headline"], build)


def block_all157(k: Runner, days: dict, build: bool = True) -> dict:
    return _measure_arms(k, "all157", calibration_settings(k), days["all"], build)


def block_curve(k: Runner, days: dict, build: bool = True) -> dict:
    k5 = arms.ARMS["K5"]
    points = curve_settings(calibration_settings(k)["K5"])
    k.prepare([(k5, a, d) for a in points for d in days["headline"]], "curve")
    result, stop = {}, []
    for a in points:
        o = k.on_paths(k5, a, days["headline"], build=build)
        result[str(a.margin_min)] = o
        stop += _with_breaches(f"K5 m={a.margin_min}", o)
    k.log(f"[curve] measured: {len(points)} points × {len(c.PATHS)} paths")
    if stop:
        raise Stop("curve: " + "; ".join(stop))
    return result


def block_exact(k: Runner, days: dict) -> dict:
    """Distance to optimum (R24, R26, R29): K5's `Settings()` plan (safety margin 0; the curve's first point)
    from the cache; every fitting set (the pool) and the chosen samples; `exact.optimality_gap` →
    `output/exact.json`."""
    a0 = Settings()
    k5 = arms.ARMS["K5"]
    head = days["headline"]
    k.prepare([(k5, a0, d) for d in head], "exact")
    k5_plan = k.plan(k5, a0, head)
    start = time.time()
    pool = exact.samples(k.data, head, k5_plan=k5_plan, count=10**9)
    chosen = exact.samples(k.data, head, k5_plan=k5_plan)
    # the sets before the buildability filter (R29): the (day, region) sets of the deliveries going by own vehicle
    g = inputs.arm_input(k.data, head)
    region = exact._region(g)
    own = k5_plan[k5_plan.vehicle_type != c.PART_LOAD].drop_duplicates("delivery_id")
    sets = own.assign(region=own.delivery_id.map(region), date=pd.to_datetime(own.date).dt.normalize())
    size = sets.groupby(["date", "region"]).delivery_id.nunique()
    in_range = size[(size >= c.PULP_MIN_DELIVERIES) & (size <= c.PULP_MAX_DELIVERIES)]
    k.log(f"[exact] samples: {len(size)} sets, {len(in_range)} in range, {len(pool)} buildable, "
          f"{len(chosen)} chosen ({time.time() - start:.0f} s)")
    start = time.time()
    u = exact.optimality_gap(k.data, chosen, a0)
    k.log(f"[exact] distance: {len(u)} samples, {u.optimal.sum()} optimal ({time.time() - start:.0f} s)")
    by_region = in_range.groupby(level="region").size()
    by_region = by_region.reindex(ordering.sort_values(by_region.index, "region"))
    d = {"key": k.plan_key, "exact_code": exact_code_identity(), "margin_min": int(u.attrs["margin_min"]),
         "sets": int(len(size)), "in_range": int(len(in_range)),
         "in_range_region": {str(b): int(n) for b, n in by_region.items()},
         "buildable": int(len(pool)), "chosen": int(len(chosen)),
         "rows": u.to_dict("records")}
    _write_json_atomic(d, k.folder / "exact.json")
    return d


def _read_json(y: Path, key: str) -> dict:
    if not y.exists():
        raise FileNotFoundError(f"{y} missing")
    d = json.loads(y.read_text(encoding="utf-8"))
    if d.get("key") != key:
        raise ValueError(f"{y} was written with other code or data")
    return d


def exact_json(k: Runner) -> dict:
    """A fresh exact.json: the plan key and the code that builds it (`exact_code_identity`) are today's."""
    d = _read_json(k.folder / "exact.json", k.plan_key)
    if d.get("exact_code") != exact_code_identity():
        raise ValueError(f"{k.folder / 'exact.json'} was written with other exact/block_exact code: run `exact`")
    return d


def _daily_cost(o) -> pd.Series:
    return o.trips.groupby("date").cost_try.sum().add(o.part_load.groupby("date").cost_try.sum(), fill_value=0.0)


# The demo's arms (R36): Lumoda, the headline arm K2 and K5 (few and full trips, with the late count beside).
DEMO_ARMS = ("K0", "K2", "K5")


def demo(k: Runner, days: dict, settings: dict[str, Settings]) -> dict:
    """The demo Monday (`DEMO_MONDAY`, path 0): the reason (is Lumoda's path-0 daily TRY the headline median),
    the trips and part-load stores of `DEMO_ARMS`; for the map the location of the DC and of every store
    (`node`, [longitude, latitude])."""
    head = days["headline"]
    day = pd.Timestamp(c.DEMO_MONDAY)
    cost = _daily_cost(k.lumoda_measurement(head, 0)).reindex(head, fill_value=0.0)
    ranked = cost.sort_values(kind="stable")
    node = k.data.tables["node"].set_index("node_id")
    store = node[node.type == "store"]
    d = {"day": day_id(day), "day_count": int(len(head)), "rank": int(list(ranked.index).index(day)) + 1,
         "median_rank": int((len(head) + 1) // 2), "day_cost_try": float(cost[day]),
         "median_cost_try": float(cost.median()),
         "location": {"dc": [float(node.longitude[c.DC]), float(node.latitude[c.DC])],
                      "stores": {m: [float(store.longitude[m]), float(store.latitude[m])] for m in sorted(store.index)}},
         "arms": {}}
    destination = k.data.tables["delivery"].set_index("delivery_id").destination
    for name in DEMO_ARMS:
        arm = arms.ARMS[name]
        p = k.plan(arm, settings[name], [day], build=False)
        o = measure.measure_late(p, k.data, 0, k.lumoda_measurement([day], 0))
        a = k.data.tables["vehicle_type"].set_index("vehicle_type")
        trips = []
        for (t, r), x in o.stops.groupby(["date", "route_no"], sort=True):
            sf = o.trips[(o.trips.date == t) & (o.trips.route_no == r)].iloc[0]
            stores = [destination[i] for i in x.sort_values("sequence").delivery_id]
            trips.append({"route_no": int(r), "vehicle_type": sf.vehicle_type, "is_hired": bool(sf.is_hired),
                          "stores": stores, "cities": [node.city[m] for m in stores],
                          "km": float(sf.km), "cost_try": float(sf.cost_try),
                          "volume_fill": float(sf.volume_dm3 / (a.volume_m3[sf.vehicle_type] * 1000)),
                          "late": int((x.window_breach | x.day_slip).sum())})
        per_city = o.part_load.destination.map(node.city).value_counts()
        per_city = per_city.reindex(ordering.sort_values(per_city.index, "city"))
        d["arms"][name] = {"settings": _settings_json(settings[name]),
                           "summary": measurement_summary(o, k.data, 1), "trips": trips,
                           "part_load_cities": {str(ci): int(n) for ci, n in per_city.items()},
                           "part_load_stores": sorted(set(map(str, o.part_load.destination)))}
    return d


def _same_column(a: pd.Series, b: pd.Series) -> bool:
    """Equal values in order; text columns compared as objects (the engine's translated columns are object,
    the published table's may be a string type)."""
    if a.dtype == object or b.dtype == object or isinstance(a.dtype, pd.StringDtype) or isinstance(b.dtype, pd.StringDtype):
        return a.astype(object).equals(b.astype(object))
    return a.equals(b)


def conservation(k: Runner, days: dict) -> dict:
    """K0's path-0 trips on the 157 Mondays equal the Monday rows of the published `lumoda_route_cost` in the
    shared columns (R2); K0's late count is the published `lumoda_route_stop`'s deliveries not on time."""
    every = days["all"]
    o = k.lumoda_measurement(every, 0)
    m = k.data.tables["lumoda_route_cost"]
    m = m[pd.to_datetime(m.date).dt.normalize().isin(every)].reset_index(drop=True)
    assert len(m), "conservation: the published table has none of the run's days"
    shared = [col for col in m.columns if col in o.trips.columns]
    left = o.trips[shared].reset_index(drop=True)
    equal = len(shared) == len(m.columns) and all(_same_column(left[col], m[col]) for col in shared)
    stop = k.data.tables["lumoda_route_stop"]
    stop = stop[pd.to_datetime(stop.date).dt.normalize().isin(every)]
    published_late = int((~stop.groupby("delivery_id").on_time.all()).sum())
    return {"k0_path0_published": bool(equal), "k0_late_published": published_late,
            "k0_late_measured": int(measure.late_count(o, o))}


def years(k: Runner, days: dict, settings: dict[str, Settings]) -> dict:
    """R35: per year (the years of the day set) every arm with its headline setting measured on the 5 paths,
    from the cached plans. `kind`: "calibration" if the year's days are calibration days, "headline" if
    headline days."""
    cal, head = set(days["calibration"]), set(days["headline"])
    every = days["all"]
    d = {}
    for year in sorted(set(every.year)):
        g = every[every.year == year]
        kind = "calibration" if set(g) <= cal else "headline" if set(g) <= head else None
        if kind is None:
            raise ValueError(f"{year} carries both calibration and headline days")
        d[str(year)] = {"kind": kind, "days": int(len(g)),
                        "arms": {name: {str(y): o for y, o in k.on_paths(arms.ARMS[name], a, g, build=False).items()}
                                 for name, a in settings.items()}}
    k.log(f"[years] measured: {len(d)} years × {len(settings)} arms × {len(c.PATHS)} paths")
    return d


def block_measure(k: Runner, days: dict) -> dict:
    """`run.json`: the measurements of the cached plans, calibration, curve, exact, scene, costs, K2–K4, demo,
    conservation."""
    cal = calibration_json(k)
    exact_d = exact_json(k)
    settings = {name: _settings(x["settings"]) for name, x in cal["arms"].items()}
    headline = block_headline(k, days, build=False)
    all157 = block_all157(k, days, build=False)
    curve = block_curve(k, days, build=False)
    cal0 = {name: k.measure(arms.ARMS[name], a, days["calibration"], 0, build=False) for name, a in settings.items()}
    run_json = {
        "keys": keys(k.data_identity),
        "parameters": {name: getattr(c, name) for name in PARAMETERS},
        "days": {name: [day_id(d) for d in g] for name, g in days.items()},
        "calibration": cal,
        "settings": {name: _settings_json(a) for name, a in settings.items()},
        "calibration_path0": cal0,
        "headline": headline,
        "all157": all157,
        "curve": curve,
        "years": years(k, days, settings),
        "exact": exact_d,
        "scene": story.scene(k),
        "costs": story.costs(k, days["headline"]),
        "k2": story.window(k, days["headline"], settings),
        "k3": story.consolidation(k, days["headline"], settings),
        "k4": story.vehicle(k, days["headline"], settings),
        "demo": demo(k, days, settings),
        "conservation": conservation(k, days),
        "plan_files": len(list((k.folder / "plans" / k.plan_key).glob("*.parquet"))),
    }
    _write_json_atomic(run_json, k.folder / "run.json")
    k.log(f"[measure] {k.folder / 'run.json'} written")
    return run_json


PARAMETERS = ("GRID_MARGIN_MIN", "GRID_DRIVING_MARGIN", "GRID_SAVINGS_LAMBDA", "MARGIN_MIN", "DRIVING_MARGIN",
              "FULL_ENUMERATION_LIMIT", "SAVINGS_LAMBDA", "LOCAL_ROUNDS", "DEPARTURE_STEP_MIN", "PULP_MIN_DELIVERIES",
              "PULP_MAX_DELIVERIES", "PULP_SAMPLES", "PULP_SEED", "PULP_TIME_LIMIT_S", "SCENE_NEAR_MIN",
              "SCENE_FAR_CITY", "DEMO_MONDAY")

BLOCK_FUNCTIONS = {"calibrate": block_calibrate, "headline": block_headline, "all157": block_all157,
                   "curve": block_curve, "exact": block_exact, "measure": block_measure}


def run(k: Runner, blocks: Sequence[str], days: dict) -> None:
    for b in blocks:
        start, peak0 = time.time(), k.peak_mb
        k.log(f"[{b}] started")
        BLOCK_FUNCTIONS[b](k, days)
        k.log(f"[{b}] done: {(time.time() - start) / 60:.1f} min; worker peak memory {k.peak_mb:.0f} MB "
              f"(before {peak0:.0f}); main process peak memory {peak_memory_mb():.0f} MB")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m route_optimisation.runner", description=__doc__.split("\n")[0])
    p.add_argument("blocks", nargs="+", choices=BLOCKS)
    p.add_argument("--workers", type=int, default=WORKERS)
    p.add_argument("--folder", type=Path, default=OUTPUT)
    p.add_argument("--log", type=Path, default=None, help="log file (default <folder>/run.log)")
    p.add_argument("--first", type=int, default=None, help="development: the first N days of every day set")
    a = p.parse_args(argv)
    log = Log(a.log or a.folder / "run.log")
    data = route_data()
    days = day_sets(data)
    if a.first is not None:  # development: the first N days; the demo day joins the headline (measure needs it)
        cal, head = days["calibration"][:a.first], days["headline"][:a.first].union([pd.Timestamp(c.DEMO_MONDAY)])
        days = {"calibration": cal, "headline": head, "all": cal.union(head)}
    k = Runner(data, folder=a.folder, workers=a.workers, log=log)
    log(f"run: {' '.join(a.blocks)}; plan key {k.plan_key}; workers {a.workers}; pid {os.getpid()}; "
        f"days {', '.join(f'{name} {len(g)}' for name, g in days.items())}")
    try:
        run(k, a.blocks, days)
    except Stop as e:
        log(f"STOP (R33): {e}")
        return 3
    except Exception as e:  # write to the log, then raise
        log(f"ERROR: {type(e).__name__}: {e}")
        raise
    log("run done")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
