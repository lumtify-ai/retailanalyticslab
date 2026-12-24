"""The runner: plans and measures the chunks in a process pool, stores the results and builds `run.json`.

    cd cases/warehouse-picking
    python -m warehouse_picking.runner calibrate headline sensitivity limit threeyear exact added_later decomposition measure

The blocks, in this order:

- `calibrate`: 2023, path 0 only; K0, K1 and every setting of the grids → `output/calibration.json`. K5 is not searched:
  it takes K4's chosen setting, with local search.
- `headline`: 2024–2025, six arms with the calibrated settings, paths 0–4.
- `sensitivity`: the same plans of the headline arm, K5 and K2, with the other values of the sorting time.
- `limit`: the headline arm (K5 if there is none, or if it is K1, which does not batch) with at most 5, 10 and 15 orders
  per tour. It does not select the headline.
- `threeyear`: the same settings in 2023, paths 1–4. Three years is the sum of 2023 and the headline, not a separate run.
  The two windows are planned separately: the last day of 2023 is not deferred, and K2's batch still open that day
  closes that day.
- `exact`: the optimality gap on small samples → `output/exact.json`.
- `added_later`: the priority rules tried after the headline had been seen (`added_later`) → `output/added_later.json`. It
  uses K5's stored batches and does not touch the files of the other blocks.
- `decomposition`: the shares of the saving that come from the full cart and from proximity, and the hours worked after
  the last shift (`decomposition`) → `output/decomposition.json`; then the same full-cart tours with plain cutoff priority
  (`combination`) → `output/combination.json`. It selects neither a setting nor the headline.
- `measure`: runs no arm grid; adds up the stored measurements and builds the scene, the demo and the days of the late
  orders → `output/run.json`, `output/demo.json`. For the days, Lumoda and the headline arm are planned again from the
  stored batches and measured (about four minutes); the fill of the tours is counted from the same batches, unmeasured.

**A job** is one chunk (`chunk`): the worker reads the chunk's tables, plans the requested arms and settings in turn and
measures each at once. The plan is not stored; what is stored is the batching of the pools and the breakdown of the
measurements. A chunk is handled by one worker at a time. If the same setting is planned again later, the digest of the
plan must equal the first one.

**Storage.** `output/measurement/<key>/<window>/<chunk>/<arm>_<setting>.json`, `output/batches/<key>/<window>/
<chunk>.npz` and `output/ledger/<key>/<window>.json`. The key is a digest of the code and the layer (`keys`): arm code
makes everything stale, measurement code the measurements. Files are written under a temporary name and put in
place; a run that was killed carries on with the same command. An error stops the run: it is logged, exit code 1.
"""

from __future__ import annotations

import argparse
import ctypes
import dataclasses
import hashlib
import importlib
import inspect
import json
import multiprocessing
import os
import sys
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from . import decomposition, combination, inputs, story, calibration, arms, measure, chunk, added_later, engine, exact
from . import constants as s
from .engine import EN_LAYER
from .setting import Setting
from .chunk import ArmJob

OUTPUT = Path(__file__).resolve().parents[1] / "output"
WORKERS = 6
WINDOWS = {"cal": s.CAL, "headline": s.HEADLINE}
SEC = s.SORTING_SEC


# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------


def _source(module) -> bytes:
    return Path(inspect.getsourcefile(module)).read_bytes().replace(b"\r\n", b"\n")


def _digest(package: str, names: Sequence[str]) -> str:
    return hashlib.sha256(b"\0".join(_source(importlib.import_module(f"{package}.{name}")) for name in names)).hexdigest()[:16]


def _joined(*chunks: str) -> str:
    return hashlib.sha256("\0".join(chunks).encode()).hexdigest()[:12]


def keys(data_identity: str | None = None) -> dict[str, str]:
    """Freshness keys: arm code (without `exact`, which builds no plan), measurement code, run code, the rules added
    later, the decomposition, the recommended combination and the layer."""

    return {"arm": _joined(_digest("warehouse_picking", [m for m in s.ARM_MODULES if m != "exact"]), engine.rules_identity()),
            "measurement": _joined(_digest("warehouse_picking", ["measure", "chunk"]), engine.measurement_identity()),
            "run": _digest("warehouse_picking", ["runner", "story", "calibration", "exact"]),
            "added_later": _digest("warehouse_picking", ["priority", "added_later"]),
            "decomposition": _digest("warehouse_picking", ["arrival", "decomposition"]),
            "combination": _digest("warehouse_picking", ["combination"]),
            "data": data_identity or engine.data_identity()}


# ---------------------------------------------------------------------------
# Log and memory
# ---------------------------------------------------------------------------


class _Memory(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("page_faults", ctypes.c_ulong),
                *((name, ctypes.c_size_t) for name in ("peak", "current", "a", "b", "c", "d", "e", "f"))]


def peak_memory_mb() -> float:
    """Peak working set of the process (MB)."""
    if os.name != "nt":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    k32, psapi, b = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi"), _Memory()
    b.cb, k32.GetCurrentProcess.restype = ctypes.sizeof(b), ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Memory), ctypes.c_ulong]
    return b.peak / 2**20 if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(b), b.cb) else float("nan")


class Log:
    def __init__(self, file_: Path):
        self.file_ = file_
        file_.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, text: str) -> None:
        lines = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
        print(lines, flush=True)
        with open(self.file_, "a", encoding="utf-8") as f:
            f.write(lines + "\n")


def _close_with_parent() -> None:
    """Start of a worker: if the main process dies (or is killed), the worker closes too and does not sit on memory."""
    def wait():
        multiprocessing.parent_process().join()
        os._exit(1)
    threading.Thread(target=wait, daemon=True).start()


def _worker(function: Callable, *args):
    """A job in the pool: (result, duration sec, the worker's peak memory MB)."""
    start = time.perf_counter()
    result = function(*args)
    return result, time.perf_counter() - start, peak_memory_mb()


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class Runner:
    """With `workers` 0 the jobs run in this process (tests). `published` is the folder of the published layer; with
    `None` there is no comparison with the published measurement."""

    def __init__(self, folder: Path = OUTPUT, workers: int = WORKERS, read: chunk.Read = measure.read_window,
                 published: Path | None = EN_LAYER, data_identity: str | None = None, windows: dict | None = None,
                 log: Callable[[str], None] = lambda text: None):
        self.folder, self.workers, self.read, self.published, self.log = Path(folder), workers, read, published, log
        self.windows = windows or WINDOWS
        self.chunks = {name: chunk.chunks(p) for name, p in self.windows.items()}
        self.keys = keys(data_identity)
        self.batch_key = _joined(self.keys["arm"], self.keys["data"])
        self.measurement_key = _joined(self.batch_key, self.keys["measurement"])
        self.added_later_key = _joined(self.measurement_key, self.keys["added_later"])
        self.decomposition_key = _joined(self.added_later_key, self.keys["decomposition"])
        self.combination_key = _joined(self.decomposition_key, self.keys["combination"])
        self._read: dict[Path, dict] = {}

    # --- pool ---

    def _run(self, block: str, jobs: list[tuple[str, float, tuple]]) -> dict:
        """Runs the (name, weight, (function, inputs…)) jobs, heaviest first; name -> result."""
        jobs = sorted(jobs, key=lambda x: -x[1])
        total, finished, start, peak, result = sum(a for _, a, _ in jobs), 0.0, time.time(), 0.0, {}

        def done(name, weight, result_):
            nonlocal finished, peak
            result[name], sec, mb = result_
            finished, peak = finished + weight, max(peak, mb)
            elapsed = time.time() - start
            self.log(f"[{block}] {len(result)}/{len(jobs)} {name}: {sec:.0f} sec; elapsed {elapsed / 60:.1f} min, left "
                     f"~{elapsed * (total / finished - 1) / 60:.0f} min; worker peak memory {peak:.0f} MB")

        if self.workers < 1:
            for name, weight, job in jobs:
                done(name, weight, _worker(*job))
            return result
        h = ProcessPoolExecutor(max_workers=min(self.workers, len(jobs)), initializer=_close_with_parent)
        try:
            futures_ = {h.submit(_worker, *job): (name, weight) for name, weight, job in jobs}
            for f in as_completed(futures_):
                done(*futures_[f], f.result())
        except BaseException:
            for p in list((h._processes or {}).values()):  # only this pool's workers; a chunk under way is not waited for
                p.terminate()
            h.shutdown(wait=False, cancel_futures=True)
            raise
        h.shutdown()
        return result

    # --- ledger and measurements ---

    def ledger(self, window: str) -> dict:
        y = self.folder / "ledger" / self.measurement_key / f"{window}.json"
        if y not in self._read:
            if not y.exists():
                p = self.chunks[window]
                n = (*s.N_GRID, *s.LIMIT_GRID)
                d = self._run("ledger", [(window, 1.0, (chunk.ledger, p, self.read, n, self.published))])[window]
                chunk.write_json(d, y)
            self._read[y] = json.loads(y.read_text(encoding="utf-8"))
        return self._read[y]

    def _folder(self, window: str, p: chunk.Chunk) -> Path:
        return self.folder / "measurement" / self.measurement_key / window / p.name

    def _measurement(self, y: Path) -> dict | None:
        if y not in self._read and y.exists():
            self._read[y] = json.loads(y.read_text(encoding="utf-8"))
        return self._read.get(y)

    def prepare(self, block: str, window: str, jobs: Sequence[ArmJob]) -> None:
        """Makes the missing measurements, then tests that every (arm, setting) plan covers the window exactly."""
        d = self.ledger(window)
        queue = []
        for p in self.chunks[window]:
            missing = [i for i in jobs
                       if any(chunk.measurement_name(*o) not in ((self._measurement(self._folder(window, p) / i.file_) or {}).get("measurement", ()))
                              for o in i.measurements)]
            if missing:
                batch = self.folder / "batches" / self.batch_key / window / f"{p.name}.npz"
                x = {"chunks": {p.name: d["chunks"][p.name]}}
                queue.append((p.name, d["chunks"][p.name]["online"], (chunk.chunk_job, p, missing, x, self._folder(window, p), batch, self.read)))
        self.log(f"[{block}] {window}: {len(jobs)} arm settings, {len(self.chunks[window])} chunks; "
                 + (f"measurements missing in {len(queue)} chunks" if queue else "all cached"))
        if queue:
            self._run(block, queue)
            self._read = {y: x for y, x in self._read.items() if "measurement" not in y.parts}
        for i in jobs:
            self._integrity(window, i)

    def _integrity(self, window: str, i: ArmJob) -> None:
        """Every order line of the window is in the arm's plans exactly once."""
        d = self.ledger(window)["chunks"]
        x = [self._measurement(self._folder(window, p) / i.file_) for p in self.chunks[window]]
        for name, mod in (("lines", 2**64), ("line_digest", 2**64)):
            if (sum(o[name] for o in x) - sum(p[name] for p in d.values())) % mod:
                raise RuntimeError(f"{window} {i.arm} {i.setting}: the window's order lines are not in the plan exactly once ({name})")

    def summary(self, window: str, arm: str, setting: Setting, path: int, sorting_sec: float = SEC, year: int | None = None) -> dict:
        """Sum of the breakdowns in the window (of one year, if `year` is given); `FileNotFoundError` if a measurement is missing."""
        x = []
        for p in self.chunks[window]:
            if year is None or p.start.year == year:
                o = self._measurement(self._folder(window, p) / ArmJob(arm, setting, ()).file_)
                if not o or chunk.measurement_name(path, sorting_sec) not in o["measurement"]:
                    raise FileNotFoundError(f"no measurement: {window} {p.name} {arm} {setting} path {path}, {sorting_sec} sec")
                x.append(o["measurement"][chunk.measurement_name(path, sorting_sec)])
        return measure.add_up(x)

    def on_paths(self, window: str, arm: str, setting: Setting, sorting_sec: float = SEC, year: int | None = None) -> dict[int, dict]:
        return {y: self.summary(window, arm, setting, y, sorting_sec, year) for y in s.PATHS}

    # --- results the blocks read ---

    def _json(self, name: str) -> dict:
        """`output/<name>.json`; if it is missing or was written by other code, an error naming the block to run again."""
        y, block = self.folder / f"{name}.json", {"calibration": "calibrate", "combination": "decomposition"}.get(name, name)
        if not y.exists():
            raise FileNotFoundError(f"{y} is missing: run the `{block}` block first")
        d = json.loads(y.read_text(encoding="utf-8"))
        if d["key"] != self._json_key(name):
            raise ValueError(f"{y} was written with other code or data: run `{block}` again")
        return d

    def _json_key(self, name: str) -> str:
        modules = {"added_later": ["priority", "added_later", "calibration"],
                   "decomposition": ["arrival", "decomposition", "priority", "added_later", "calibration"],
                   "combination": ["combination", "arrival", "decomposition", "priority", "added_later", "calibration"]}.get(name, [name])
        return _joined(self.measurement_key, _digest("warehouse_picking", modules))

    def calibration(self) -> dict:
        return self._json("calibration")

    def settings(self) -> dict[str, Setting]:
        """Arm -> headline setting, from `calibration.json`."""
        cal, fields = self.calibration()["arms"], [f.name for f in dataclasses.fields(Setting)]
        return {name: Setting(**{a: cal[name]["setting"][a] for a in fields}) if name in cal else Setting() for name in s.ARM_ORDER}

    def headline(self, year: int | None = None) -> dict[str, dict[int, dict]]:
        return {name: self.on_paths("headline", name, a, year=year) for name, a in self.settings().items()}

    def year2023(self) -> dict[str, dict[int, dict]]:
        return {name: self.on_paths("cal", name, a) for name, a in self.settings().items()}

    def _sensitivity_arms(self) -> list[str]:
        return list(dict.fromkeys(name for name in (measure.headline_arm(self.headline())[0], "K5", "K2") if name))

    def sensitivity(self) -> dict[str, dict[float, dict[int, dict]]]:
        a = self.settings()
        return {name: {float(x): self.on_paths("headline", name, a[name], float(x)) for x in s.SORTING_GRID}
                for name in self._sensitivity_arms()}

    def _limit_settings(self) -> tuple[str, dict[int, Setting]]:
        arm = measure.headline_arm(self.headline())[0]
        arm = "K5" if arm in (None, "K1") else arm  # K1 does not batch: the order limit does nothing to it
        return arm, {n: dataclasses.replace(self.settings()[arm], max_orders=n) for n in s.LIMIT_GRID}

    def limit(self) -> tuple[str, dict[int, dict[int, dict]]]:
        arm, settings = self._limit_settings()
        return arm, {n: self.on_paths("headline", arm, a) for n, a in settings.items()}


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------


def _paths(sorting_sec: float = SEC) -> tuple[tuple[int, float], ...]:
    return tuple((y, float(sorting_sec)) for y in s.PATHS)


def block_calibrate(k: Runner) -> None:
    path0 = ((0, SEC),)
    searched = {name: arms.ARMS[name].grid() for name in ("K2", "K3", "K4")}
    k.prepare("calibrate", "cal", [ArmJob("K0", Setting(), path0), ArmJob("K1", Setting(), path0),
                                   *(ArmJob(name, a, path0) for name, settings in searched.items() for a in settings)])
    lumoda = k.summary("cal", "K0", Setting(), 0)
    result = {}

    def select(name, settings):
        t = calibration.table([(a, k.summary("cal", name, a, 0)) for a in settings], lumoda)
        i, held_ = calibration.choice(t)
        a = settings[i]
        result[name] = {"setting": {**dataclasses.asdict(a), "identity": a.identity}, "position": i, "margin_held": held_,
                        "table": t.replace(np.inf, None).to_dict("records")}
        k.log(f"[calibrate] {name}: {a}; margin {'held' if held_ else 'NOT HELD'}; "
              f"after-shift {t.after_hours[i]:.0f} / {lumoda['started_after_hours']:.0f} hours; {t.hours[i]:.0f} hours (Lumoda "
              f"{lumoda['picker_hours']:.0f}), late store {t.late_store[i]} / {lumoda['missed_cutoff_store']}, "
              f"late online {t.late_online[i]} / {lumoda['missed_cutoff_online']}")
        return a

    for name, settings in searched.items():
        a = select(name, settings)
    k5 = dataclasses.replace(a, local_rounds=s.LOCAL_ROUNDS)  # a: K4's
    k.prepare("calibrate", "cal", [ArmJob("K5", k5, path0)])
    select("K5", [k5])
    chunk.write_json({"key": k._json_key("calibration"), "lumoda": lumoda, "arms": result}, k.folder / "calibration.json")


def block_headline(k: Runner) -> None:
    k.prepare("headline", "headline", [ArmJob(name, a, _paths()) for name, a in k.settings().items()])
    arm, passing = measure.headline_arm(k.headline())
    k.log(f"[headline] headline arm: {arm or 'none (no arm passes the condition)'}; passing: {', '.join(passing) or '—'}")


def block_sensitivity(k: Runner) -> None:
    measurements = tuple(o for x in s.SORTING_GRID for o in _paths(x))
    a = k.settings()
    k.prepare("sensitivity", "headline", [ArmJob(name, a[name], measurements) for name in k._sensitivity_arms()])


def block_limit(k: Runner) -> None:
    arm, settings = k._limit_settings()
    k.prepare("limit", "headline", [ArmJob(arm, a, _paths()) for a in settings.values()])


def block_threeyear(k: Runner) -> None:
    k.prepare("threeyear", "cal", [ArmJob(name, a, _paths()) for name, a in k.settings().items()])


def exact_job(window: tuple, setting: Setting, read: chunk.Read) -> dict:
    g = inputs.arm_input(read(*map(pd.Timestamp, window)), *window)
    u = exact.optimality_gap(exact.samples(g, s.EXACT_SAMPLES, s.EXACT_SEED), setting)
    return {"example": u.example.to_dict("records"), "mean": u.mean.to_dict(), "worst": u.worst.to_dict()}


def block_exact(k: Runner) -> None:
    d = k._run("exact", [("exact", 1.0, (exact_job, k.windows["headline"], k.settings()["K5"], k.read))])["exact"]
    chunk.write_json({"key": k._json_key("exact"), **d}, k.folder / "exact.json")


PARAMETERS = ("CAL", "HEADLINE", "PATHS", "N_GRID", "WAVE_GRID_K3", "WAVE_GRID_K4", "LAST_GRID", "EVENING_GRID",
              "DEFER_GRID", "LOCAL_ROUNDS", "LATE_MARGIN", "OVERTIME_FACTOR", "SORTING_SEC", "SORTING_GRID", "MAX_ORDERS", "LIMIT_GRID",
              "PLAN_SPEED_M_SEC", "PLAN_LINE_SEC", "POOL_MAX", "EXACT_SAMPLES", "EXACT_SEED")


def block_measure(k: Runner) -> None:
    head, (limit_arm, limit), exact_d, added_later_d = k.headline(), k.limit(), k._json("exact"), k._json("added_later")
    arm, passing = measure.headline_arm(head)
    for name, a in k.settings().items():
        for p in k.windows:
            k._integrity(p, ArmJob(name, a, ()))
    ledger = {name: k.ledger(name)["chunks"].values() for name in k.windows}
    demo_d, demo_summary = story.demo(k, arm)
    for name, x in demo_d["arms"].items():
        x |= {"headline_late": {"store": head[name][0]["missed_cutoff_store"], "online": head[name][0]["missed_cutoff_online"]},
              "passed": name == "K0" or name in passing}
    chunk.write_json(demo_d, k.folder / "demo.json", indent_=None)
    chunk.write_json({
        "keys": k.keys,
        "parameters": {name: getattr(s, name) for name in PARAMETERS},
        "window": {name: {"day": sum(len(p["day"]) for p in d), **{x: sum(p[x] for p in d) for x in ("order", "online", "lines")}}
                   for name, d in ledger.items()},
        "calibration": k.calibration(),
        "waves": [{"wave_min": a.wave_min, "measurement": k.summary("cal", "K3", a, 0)} for a in arms.ARMS["K3"].grid()],
        "settings": {name: dataclasses.asdict(a) for name, a in k.settings().items()},
        "headline_arm": arm, "passing": passing,
        "headline": head,
        "years": {year: k.headline(year) for year in sorted({p.start.year for p in k.chunks["headline"]})},
        "sensitivity": k.sensitivity(),
        "limit": {"arm": limit_arm, "measurement": limit},
        "year2023": k.year2023(),
        "exact": exact_d,
        "added_later": added_later_d,
        "decomposition": k._json("decomposition"),
        "combination": k._json("combination"),
        "scene": story.scene(k, arm),
        "late_days": story.late_days(k, arm),
        "fill": story.fill(k, arm),
        "demo": demo_summary,
        "published": {name: measure.add_up([p["published"] for p in d]) if k.published else None for name, d in ledger.items()},
    }, k.folder / "run.json")
    k.log(f"[measure] run.json and demo.json ({(k.folder / 'demo.json').stat().st_size / 1024:.0f} KB) written; headline arm {arm}")


BLOCKS = {"calibrate": block_calibrate, "headline": block_headline, "sensitivity": block_sensitivity, "limit": block_limit,
          "threeyear": block_threeyear, "exact": block_exact, "added_later": added_later.block, "decomposition": combination.block, "measure": block_measure}


def main(argv: list[str] | None = None) -> int:
    a = argparse.ArgumentParser(prog="python -m warehouse_picking.runner", description=__doc__.split("\n")[0])
    a.add_argument("blocks", nargs="+", choices=list(BLOCKS))
    a.add_argument("--workers", type=int, default=WORKERS)
    a.add_argument("--folder", type=Path, default=OUTPUT)
    a = a.parse_args(argv)
    log = Log(a.folder / "run.log")
    k = Runner(a.folder, a.workers, log=log)
    log(f"run: {' '.join(a.blocks)}; {a.workers} workers; pid {os.getpid()}; key {k.measurement_key} (batches {k.batch_key})")
    for name in a.blocks:
        start = time.time()
        try:
            BLOCKS[name](k)
        except Exception as e:
            log(f"[{name}] ERROR: {type(e).__name__}: {e}\n{traceback.format_exc()}run stopped")
            return 1
        log(f"[{name}] done: {(time.time() - start) / 60:.1f} min; main process peak memory {peak_memory_mb():.0f} MB")
    log("run finished")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
