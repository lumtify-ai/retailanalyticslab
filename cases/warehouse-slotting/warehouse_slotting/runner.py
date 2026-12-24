"""The runner: builds the slottings, measures them under two picking methods, stores the results, chooses the settings and collects `run.json`.

    cd cases/warehouse-slotting
    python -m warehouse_slotting.runner search calibrate headline measure

The blocks, in this order:

- `search`: search time by shelf level (history window), the rate-of-sale window W (calibration window) and the error of the line forecast →
  `output/search.json`. The table of errors is only for the limits in the report; it chooses nothing.
- `calibrate`: calibration window, path 0 only. S0; S2 × `ALPHA_GRID` → α; with that α S4 × `P_GRID` × `H_GRID` → p, h; separately for each picking
  method (O, F). Then, without affecting the choice, S1, S3, S5 and S5 without the limit on swaps → `output/calibration.json`. It does not read the
  headline window.
- `headline`: 2024–2025, S0–S5 and the three comparison arms with the calibrated settings, paths 0–4. If S0 does not give the hours the picking case
  published, the run stops.
- `measure`: builds no slotting and measures no arm; adds up what is stored, counts the aisle shares and the refill walk, and builds the scene and the demo
  (`story`) → `output/run.json`, `output/demo.json`. To choose the day of the demo it runs S0 again day by day on path 0.

**Two jobs, two stores.**

- *Slotting*: an arm's table for the whole window with one setting. Everything the arms see (`arms.Context`) is read from the start of the data, built once
  and written to `output/context/`, and the workers take it from there. The result is `output/slotting/<key>/<window>/<arm>_<setting>[_<method>].parquet`,
  with a `.json` next to it that holds its nights and the moving the arm counted itself. The name has only the setting the arm reads (`FIELDS_READ`): only
  S5 reads the method, and the other arms' table is the same file for both methods.
- *Measurement*: a chunk (half a month). The worker reads its own days only and takes the slottings from their files → `output/measurement/<key>/
  <window>/<chunk>/<method>_<slotting digest>.json`. The name is a digest of the **content** of the slotting: if the arm code changes and gives the same
  table, it is not measured again.

The slotting key is a digest of the arms, of the part of `warehouse_picking` that builds plans, and of the data; the measurement key of the code that
measures, the engine and the data (`keys`). Files are written under a temporary name and put in place; a run that was killed carries on with the same
command. An error stops the run: it is logged, exit code 1. The process pool, the log and the memory reading are the picking case's
(`warehouse_picking.runner`).
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import functools
import hashlib
import json
import os
import pickle
import sys
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from warehouse_picking import chunk as pchunk
from warehouse_picking import measure as pmeasure
from warehouse_picking import runner as pr
from warehouse_picking.decomposition import add_up as add_up_working
from warehouse_picking.engine import LogisticsData

from . import arms, calibration, chunk, history, measure, moving, search, side, slotting, story
from . import constants as s
from . import expected as ex
from .arms import SlottingSetting
from .engine import PRODUCT_FILE, SLOTTING_FILE

OUTPUT = Path(__file__).resolve().parents[1] / "output"
WORKERS = 9  # the number of chunks in calibration
CONTEXT_WORKERS = 2  # the context is read from the start of the data: 2023 alone is ~1.2 GB per worker
WINDOWS = {"cal": s.CAL, "headline": s.HEADLINE}
ONE_DAY = slotting.ONE_DAY

ARM = {**arms.ARMS, arms.S5_UNLIMITED.name: arms.S5_UNLIMITED}
UNLIMITED = arms.S5_UNLIMITED.name
# The fields of `SlottingSetting` an arm reads; an arm that is not listed reads none
FIELDS_READ = {"S2": ("alpha",), "S3": ("alpha",), "foresight": ("alpha",),
               **dict.fromkeys(("S4", "S5", UNLIMITED), ("alpha", "p", "h"))}
METHOD_READERS = ("S5", UNLIMITED)  # the pair frequency comes from the tours of the method
# The modules that make neither a slotting nor a measurement stale but write `output/*.json`
RUN_MODULES = ("side", "measure", "calibration", "runner", "story")


# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------


def keys(data_identity: str | None = None) -> dict[str, str]:
    """Freshness keys: `slotting`, `measurement` and the `data` in both (the layer and the product table)."""
    t = pr.keys(data_identity)
    data = pr._joined(t["data"], data_identity or hashlib.sha256(PRODUCT_FILE.read_bytes()).hexdigest())
    return {"slotting": pr._joined(t["arm"], pr._digest("warehouse_picking", ["priority", "arrival"]), pr._digest("warehouse_slotting", ("engine", *s.SLOTTING_MODULES)), data),
            "measurement": pr._joined(*(t[name] for name in ("arm", "measurement", "added_later", "decomposition", "combination")),
                                      pr._digest("warehouse_slotting", ["constants", "slotting", "chunk"]), data),
            "data": data}


# ---------------------------------------------------------------------------
# Jobs (in the worker process)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Job:
    """An arm and its setting, to be measured under a picking method."""
    method: str
    arm: str
    setting: SlottingSetting

    @property
    def method_read(self) -> str | None:
        return self.method if self.arm in METHOD_READERS else None

    @property
    def slotting(self) -> str:
        """The name of the slotting file: only the setting and the method the arm reads (`FIELDS_READ`)."""
        setting = SlottingSetting(**{a: getattr(self.setting, a) for a in FIELDS_READ.get(self.arm, ())})
        return "_".join(x for x in (self.arm, setting.identity, self.method_read) if x)


def read_all(start, end) -> LogisticsData:
    """The tables of `warehouse_picking.measure.read_window` and what the arms want besides: the published `slotting`, the `product` table, and the tours of
    the history window (only `search.estimate` reads them)."""
    v = pmeasure.read_window(start, end)
    extra = {"slotting": pd.read_parquet(SLOTTING_FILE), "product": history.read_products(), search.TABLE: search.read_tours()}
    return dataclasses.replace(v, tables={**v.tables, **extra})


def _in_place(destination: Path, write: Callable[[Path], object]) -> None:
    """`write` writes under a temporary name, and the file is then put in place."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.{os.getpid()}.tmp")
    write(temporary)
    pchunk.put_in_place(temporary, destination)


def estimate_job(window, whole) -> dict:
    return search.estimate(whole(*window), window)._asdict()


def _error_records(t: pd.DataFrame, **extra) -> list[dict]:
    """The table of `measure.forecast_error`, with the error of each class (`None` for a class without actual lines)."""
    return [{**extra, "class": name, **x, "error": x["absolute"] / x["actual"] if x["actual"] else None} for name, x in t.to_dict("index").items()]


def rate_job(history_start, window, whole) -> dict:
    """W, its table and the error of the forecast: from the first night of the window to its end (with every W), and over the next 28 days on the Mondays W
    was chosen on (with the chosen W). The lists are those of the published slotting of the day."""
    data = whole(history_start, window[1])
    start, end = map(pd.Timestamp, window)
    daily, product, lumoda = history.daily_lines(data), history.products(data), slotting.lumoda(data, window)
    w, table = ex.choose_w(daily, product, window)
    horizon = (ex.W_HORIZON - 1) * ONE_DAY
    weeks = sum(measure.forecast_error(daily, product, moving._of_day(lumoda, day).index, day, day + horizon, w)
                for day in pd.date_range(start, end - horizon, freq="W-MON"))
    listing = moving._of_day(lumoda, start).index
    return {"w": w, "w_table": table.to_dict("records"),
            "season_start": [x for a in ex.W_GRID for x in _error_records(measure.forecast_error(daily, product, listing, start, end, a), w=a)],
            "four_weeks": _error_records(weeks)}


def context_job(window, history_start, estimate: search.Estimate, w: int, method: str | None, whole, destination: Path) -> None:
    """Writes the arms' context, with all slots of the warehouse (`side.refills` wants the reserve). If `method` is given, with the tours of that method (S5),
    otherwise without tours (the other arms)."""
    data = whole(history_start, window[1])
    b = arms.context(data, window, estimate, w, method or "O", data_start=history_start, tours=method is not None)
    _in_place(destination, lambda y: y.write_bytes(pickle.dumps((b, data.tables["dc_location"]), protocol=pickle.HIGHEST_PROTOCOL)))


@functools.lru_cache(maxsize=1)
def _context(file_: Path) -> tuple[arms.Context, pd.DataFrame]:
    return pickle.loads(file_.read_bytes())


def slotting_job(context_file: Path, i: Job, destination: Path) -> None:
    """The arm's table (`.parquet`) and its record (`.json`, written last: if it is there the job is done)."""
    (b, _), record = _context(context_file), []
    d = ARM[i.arm].build(b, i.setting, *([record] if i.arm in arms.MOVING else []))
    slotting.validate(d, b.location)
    g = moving.nights(d, b.window, b.daily.first_line_day, b.product.set_index("product_id").launch, b.location)
    _in_place(destination, lambda y: d.to_parquet(y, index=False))
    pchunk.write_json({"digest": slotting.digest(d), "nights": measure.night_records(g),
                       "decisions": [{**k._asdict(), "date": f"{k.date:%Y-%m-%d}"} for k in record]}, destination.with_suffix(".json"))


def chunk_job(p: pchunk.Chunk, jobs: Sequence[tuple[str, str, Path, tuple[int, ...]]], folder: Path, read) -> None:
    """The missing measurements of the chunk. `jobs`: picking method, digest of the slotting, its file, paths to measure. When a path is added to a stored
    measurement, the plan must be the stored one. The chunk's own line digest (`lines.json`) is written here too."""
    read = functools.lru_cache(maxsize=1)(read)  # all measurements read the same tables
    for method, digest, file_, paths in jobs:
        d = pd.read_parquet(file_)
        if slotting.digest(d) != digest:
            raise RuntimeError(f"{file_}: does not match the digest in the slotting's record")
        new = chunk.measure_chunk(p, d, method, paths, read)
        new |= {name: {str(path): x for path, x in new[name].items()} for name in ("breakdown", "working")}
        y = folder / f"{method}_{digest}.json"
        if y.exists():
            old = json.loads(y.read_text(encoding="utf-8"))
            if old["plan"] != new["plan"]:
                raise RuntimeError(f"{y}: the same slotting gave a different plan")
            new |= {name: old[name] | new[name] for name in ("breakdown", "working")}
        pchunk.write_json(new, y, indent_=None)
    if not (y := folder / "lines.json").exists():
        pchunk.write_json(chunk.chunk_digest(p, read), y)


def side_job(context_file: Path, file_: Path) -> dict:
    """The measures of a slotting that do not go into the hours (`side`; from `story` the spread and the transition night), with the lines of the window."""
    (b, dc), d = _context(context_file), pd.read_parquet(file_)
    x = measure.window_daily(b.daily, b.window)
    return {"aisle": side.aisle_share(side.slot_lines(d, x)), "refills": side.refills(d, x, dc),
            "spread": story.spread(b, d), "transition": story.transition(b, d)}


def story_job(context_file: Path, files: dict[str, dict[str, Path]], hours_by_day: pd.Series, names, read) -> dict:
    """Warehouse, scene and demo (`story`). `files`: method -> arm -> slotting; `hours_by_day`: day -> hours of S0 with the full cart."""
    b, _ = _context(context_file)
    d = {y: {name: pd.read_parquet(file_) for name, file_ in x.items()} for y, x in files.items()}
    data, summary = story.demo(b, hours_by_day, {y: {name: x[name] for name in story.DEMO_ARMS} for y, x in d.items()}, functools.lru_cache(maxsize=1)(read))
    return {"dc": story.dc(b), "scene": story.scene(b, names(), {y: {name: t for name, t in x.items() if name != "S0"} for y, x in d.items()}),
            "demo": (data, summary | {"total_of_the_days": float(hours_by_day.sum())})}


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class Runner:
    """With `workers` 0 the jobs run in this process (tests). `read` reads the tables of the chunks, `whole` those of the arms; the first day of `history` is
    the start of the data. `published`: the headline hours S0 must give under each method, not compared if `None`. `names` reads what the reader is told the
    products are."""

    def __init__(self, folder: Path = OUTPUT, workers: int = WORKERS, read: pchunk.Read = pmeasure.read_window, whole: pchunk.Read = read_all,
                 data_identity: str | None = None, windows: dict | None = None, history: tuple = s.HISTORY,
                 published: dict | None = s.PUBLISHED_HOURS, log: Callable[[str], None] = lambda text: None,
                 names: Callable[[], pd.DataFrame] = story.product_names):
        self.folder, self.workers, self.read, self.whole, self.log, self.names = Path(folder), workers, read, whole, log, names
        self.windows, self.history, self.published = windows or WINDOWS, history, published
        self.chunks = {name: pchunk.chunks(p) for name, p in self.windows.items()}
        self.data_identity, self.keys = data_identity, keys(data_identity)
        self._code = self._code_now()
        self._read: dict[Path, dict] = {}

    # --- freshness ---

    def _code_now(self) -> dict[str, str]:
        return {**keys(self.data_identity), "run": pr._digest("warehouse_slotting", RUN_MODULES)}

    def fresh(self) -> None:
        """Stops if code or data changed after the run started: the workers read the modules from disk again, and their results would be written under the old
        key."""
        if old := [name for name, x in self._code_now().items() if x != self._code[name]]:
            raise RuntimeError(f"changed during the run: key {', '.join(old)}; start the run again")

    def _run(self, block: str, jobs: list[tuple[str, float, tuple]]) -> dict:
        """The pool is the picking case's; it reads only `workers` and `log` from `self`."""
        self.fresh()
        return pr.Runner._run(self, block, jobs)

    # --- what is stored ---

    def _measurement(self, y: Path) -> dict | None:
        if y not in self._read and y.exists():
            self._read[y] = json.loads(y.read_text(encoding="utf-8"))
        return self._read.get(y)

    def _slotting(self, window: str, i: Job) -> Path:
        return self.folder / "slotting" / self.keys["slotting"] / window / f"{i.slotting}.parquet"

    def _record(self, window: str, i: Job) -> dict:
        y = self._slotting(window, i).with_suffix(".json")
        if (x := self._measurement(y)) is None:
            raise FileNotFoundError(f"no measurement: {window} {i} (its slotting has not been built)")
        return x

    def _context_file(self, window: str, method: str | None) -> Path:
        return self.folder / "context" / self.keys["slotting"] / f"{window}_{method or 'shared'}.pkl"

    def _chunk_folder(self, window: str, p: pchunk.Chunk) -> Path:
        return self.folder / "measurement" / self.keys["measurement"] / window / p.name

    def _json_key(self, name: str) -> str:
        """All of them carry a digest of the arm code, of `measure` and of the runner; `calibration.json` also of the measurement and the selection rule,
        `run.json` of all of `RUN_MODULES`."""
        if name == "search":
            return pr._joined(self.keys["slotting"], pr._digest("warehouse_slotting", ["measure", "runner"]))
        return pr._joined(self.keys["slotting"], self.keys["measurement"],
                          pr._digest("warehouse_slotting", RUN_MODULES if name == "run" else ["measure", "runner", name]))

    def _json(self, name: str) -> dict:
        """`output/<name>.json`; if it is missing or was written with other code, an error that names the block to run again."""
        y, block = self.folder / f"{name}.json", {"calibration": "calibrate"}.get(name, name)
        if (d := self._measurement(y)) is None:
            raise FileNotFoundError(f"{y} is missing: run the `{block}` block first")
        if d["key"] != self._json_key(name):
            raise ValueError(f"{y} was written with other code or data: `{block}` must be run again")
        return d

    def _write_json(self, name: str, d: dict) -> None:
        self.fresh()
        pchunk.write_json({"key": self._json_key(name), **d}, y := self.folder / f"{name}.json")
        self._read.pop(y, None)

    def estimate(self) -> search.Estimate:
        x = self._json("search")["estimate"]
        return search.Estimate(**x | {"level_sec": tuple(x["level_sec"])})

    def calibration(self) -> dict:
        return self._json("calibration")

    def settings(self) -> dict[str, dict[str, SlottingSetting]]:
        """Method -> arm -> headline setting. α is inherited from S2, p and h from S4; the default setting for an arm that does not read them."""
        chosen = self.calibration()["chosen"]
        return {y: {name: SlottingSetting(**{a: chosen[y][a] for a in FIELDS_READ.get(name, ())}) for name in s.ARM_ORDER + s.COMPARISON}
                for y in s.METHODS}

    # --- building and measuring ---

    def build(self, block: str, window: str, jobs: Sequence[Job]) -> None:
        """Builds the missing slottings (and their contexts first)."""
        missing = {y: i for i in jobs if not (y := self._slotting(window, i)).with_suffix(".json").exists()}
        if not missing:
            return
        estimate, w = self.estimate(), self._json("search")["w"]
        contexts = {y: self._context_file(window, y) for y in dict.fromkeys(i.method_read for i in missing.values())}
        absent = {y: file_ for y, file_ in contexts.items() if not file_.exists()}
        if absent:
            pool = copy.copy(self)
            pool.workers = min(self.workers, CONTEXT_WORKERS)
            pool._run(f"{block} context", [(file_.stem, 1.0, (context_job, self.windows[window], self.history[0], estimate, w, y, self.whole, file_))
                                           for y, file_ in absent.items()])
        weeks = self._days(window) / 7

        def weight(i: Job) -> float:  # number of decision nights; a night of S5 is long
            nights = 2 + (weeks / i.setting.p if "p" in FIELDS_READ.get(i.arm, ()) else 0)
            return nights * (4 if i.method_read else 1)
        self._run(f"{block} slotting", [(y.stem, weight(i), (slotting_job, contexts[i.method_read], i, y)) for y, i in missing.items()])

    def _days(self, window: str) -> int:
        return sum(len(p.days) for p in self.chunks[window])

    def prepare(self, block: str, window: str, jobs: Sequence[Job], paths: Sequence[int]) -> None:
        """Builds the missing slottings, measures the missing paths, then tests that every plan covers the window exactly."""
        self.fresh()
        self.build(block, window, jobs)
        to_measure = {(i.method, self._record(window, i)["digest"]): self._slotting(window, i) for i in jobs}
        queue = []
        for p in self.chunks[window]:
            folder, missing = self._chunk_folder(window, p), []
            for (method, digest), file_ in to_measure.items():
                there = (self._measurement(folder / f"{method}_{digest}.json") or {"breakdown": ()})["breakdown"]
                if left := tuple(y for y in paths if str(y) not in there):
                    missing.append((method, digest, file_, left))
            if missing or not (folder / "lines.json").exists():
                queue.append((p.name, float(len(p.days)), (chunk_job, p, missing, folder, self.read)))
        self.log(f"[{block}] {window}: {len(jobs)} arm settings, {len(to_measure)} separate measurements, {len(self.chunks[window])} chunks; "
                 + (f"measurements missing in {len(queue)} chunks" if queue else "all stored"))
        if queue:
            self._run(block, queue)
            self._read = {y: x for y, x in self._read.items() if "measurement" not in y.parts}
        for i in jobs:
            self._integrity(window, i)

    def lines(self, window: str) -> dict:
        """The number of the window's order lines and their digest independent of order (mod 2^64)."""
        x = [self._measurement(self._chunk_folder(window, p) / "lines.json") for p in self.chunks[window]]
        return {"lines": sum(o["lines"] for o in x), "line_digest": sum(o["line_digest"] for o in x) % 2**64}

    def _parts(self, window: str, i: Job, paths: Sequence[int], year: int | None = None) -> list[dict]:
        name, x = f"{i.method}_{self._record(window, i)['digest']}.json", []
        for p in self.chunks[window]:
            if year is None or p.start.year == year:
                o = self._measurement(self._chunk_folder(window, p) / name)
                if o is None or any(str(y) not in o["breakdown"] for y in paths):
                    raise FileNotFoundError(f"no measurement: {window} {p.name} {i} paths {tuple(paths)}")
                x.append(o)
        return x

    def _integrity(self, window: str, i: Job) -> None:
        """Every order line of the window exactly once in the arm's plans."""
        x = self._parts(window, i, ())
        for name, there in self.lines(window).items():
            if (sum(o[name] for o in x) - there) % 2**64:
                raise RuntimeError(f"{window} {i}: the order lines of the window are not in the plan exactly once ({name})")

    def result(self, window: str, i: Job, paths: Sequence[int], year: int | None = None) -> measure.Result:
        """Sum of the measurements in the window (or in `year`), and the nights; `FileNotFoundError` without a measurement."""
        x, record = self._parts(window, i, paths, year), self._record(window, i)
        nights = measure.night_table(record["nights"])
        decisions = [k for k in record["decisions"] if year is None or int(k["date"][:4]) == year]
        return measure.Result({y: pmeasure.add_up([o["breakdown"][str(y)] for o in x]) for y in paths},
                              {y: add_up_working([o["working"][str(y)] for o in x]) for y in paths},
                              nights if year is None else nights[nights.date.dt.year == year].reset_index(drop=True), decisions, record["digest"])


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------


def block_search(k: Runner) -> None:
    cal = k.windows["cal"]
    x = k._run("search", [("estimate", 2.0, (estimate_job, k.history, k.whole)), ("rate window", 1.0, (rate_job, k.history[0], cal, k.whole))])
    k._write_json("search", {"estimate": x["estimate"], **x["rate window"]})
    e = k.estimate()
    k.log(f"[search] levels 1–4: {' / '.join(f'{a:.2f}' for a in e.level_sec)} sec; {e.tour} tours; W = {x['rate window']['w']} weeks")


def _decision_hours(decisions: Sequence[dict]) -> float | None:
    """The moving hours the arm counted in its own sums; `None` for an arm that does not price moving."""
    return sum(x["move_sec"] + x["swap_sec"] for x in decisions) / 3600 if decisions else None


def _measure_row(x: measure.Result) -> dict:
    """The numbers calibration sees: path 0 only."""
    o = x.breakdown[0]
    return {"picking_hours": o["picker_hours"], "moving_hours": moving.hours(x.nights), "late_store": o["missed_cutoff_store"],
            "late_online": o["missed_cutoff_online"], "moved": int(x.nights.products.sum()), "loops": int(x.nights.loops.sum()),
            "night_count": len(x.nights), "decision_hours": _decision_hours(x.decisions), "swaps": sum(a["swaps"] for a in x.decisions),
            "most_swaps": max((a["swaps"] for a in x.decisions), default=0), "digest": x.digest}


def block_calibrate(k: Runner) -> None:
    path0, grids = (0,), {"alpha": s.ALPHA_GRID, "p": s.P_GRID, "h": s.H_GRID}

    def measured(jobs: Sequence[Job]) -> dict[Job, dict]:
        k.prepare("calibrate", "cal", jobs, path0)
        return {i: _measure_row(k.result("cal", i, path0)) for i in jobs}

    def records(t: pd.DataFrame) -> list[dict]:
        return t.replace([np.inf, np.nan], None).to_dict("records")

    def choose(method: str, measurements: dict[Job, dict]) -> tuple[SlottingSetting, dict]:
        t = calibration.table([(i.setting, o) for i, o in measurements.items()], s0[method])
        position, held = calibration.choice(t)
        r = t.loc[position]
        k.log(f"[calibrate] {method} {next(iter(measurements)).arm}: {r.identity}; condition {'held' if held else 'NOT HELD'}; total {r.hours:.0f} hours (picking "
              f"{r.picking_hours:.0f} + moving {r.moving_hours:.0f}; S0 {s0[method]['picking_hours'] + s0[method]['moving_hours']:.0f}); late store "
              f"{r.late_store} / {s0[method]['late_store']}, late online {r.late_online} / {s0[method]['late_online']}")
        return list(measurements)[position].setting, {"position": position, "held": held, "table": records(t)}

    alpha_jobs = {y: [Job(y, "S2", SlottingSetting(a)) for a in s.ALPHA_GRID] for y in s.METHODS}
    s0_jobs = {y: Job(y, "S0", SlottingSetting()) for y in s.METHODS}
    o = measured([*s0_jobs.values(), *(i for x in alpha_jobs.values() for i in x)])
    s0 = {y: o[i] for y, i in s0_jobs.items()}
    alpha = {y: choose(y, {i: o[i] for i in x}) for y, x in alpha_jobs.items()}

    ph_jobs = {y: [Job(y, "S4", dataclasses.replace(alpha[y][0], p=p, h=h)) for p in s.P_GRID for h in s.H_GRID] for y in s.METHODS}
    o = measured([i for x in ph_jobs.values() for i in x])
    ph = {y: choose(y, {i: o[i] for i in x}) for y, x in ph_jobs.items()}

    # after the choice, for information: the other arms with the same setting
    info = measured([Job(y, name, ph[y][0]) for y in s.METHODS for name in ("S1", "S3", "S5", UNLIMITED)])
    chosen = {y: dataclasses.asdict(ph[y][0]) for y in s.METHODS}
    k._write_json("calibration", {
        "chosen": chosen,
        "at_the_edge": {y: [a for a, grid in grids.items() if calibration.at_the_edge(chosen[y][a], grid)] for y in s.METHODS},
        "s0": s0, "alpha": {y: x for y, (_, x) in alpha.items()}, "ph": {y: x for y, (_, x) in ph.items()},
        "info": {y: {i.arm: records(calibration.table([(i.setting, x)], s0[y]))[0] for i, x in info.items() if i.method == y} for y in s.METHODS},
        "lines": k.lines("cal"),
    })
    for y, x in k.calibration()["info"].items():
        k.log(f"[calibrate] {y} chosen {ph[y][0].identity} (at the edge of the grid: {', '.join(k.calibration()['at_the_edge'][y]) or '—'}); "
              + "; ".join(f"{name} {r['hours']:.0f}" for name, r in x.items()))


def _headline_jobs(k: Runner) -> dict[str, dict[str, Job]]:
    return {y: {name: Job(y, name, a) for name, a in x.items()} for y, x in k.settings().items()}


def _published(k: Runner, s0: dict[str, measure.Result]) -> dict | None:
    """Are the picking hours of S0 (without moving, median of the paths) those the picking case published."""
    if k.published is None:
        return None
    hours = {y: pmeasure.median_(x.breakdown) for y, x in s0.items()}
    return {y: {"hours": hours[y], "published": k.published[y], "held": round(hours[y]) == k.published[y]} for y in hours}


def _check_published(k: Runner, s0: dict[str, measure.Result]) -> dict | None:
    """`_published`; an error for a method that does not match."""
    x = _published(k, s0)
    for y, a in (x or {}).items():
        if not a["held"]:
            raise RuntimeError(f"{y}: the picking hours of S0 are {a['hours']:.1f}, the picking case published {a['published']}")
    return x


def block_headline(k: Runner) -> None:
    """S0 is measured first and compared with the published number; if it does not match, the other arms are not built at all."""
    jobs = _headline_jobs(k)
    k.prepare("headline S0", "headline", [x["S0"] for x in jobs.values()], s.PATHS)
    _check_published(k, {y: k.result("headline", x["S0"], s.PATHS) for y, x in jobs.items()})
    k.prepare("headline", "headline", [i for x in jobs.values() for i in x.values()], s.PATHS)
    for y, x in jobs.items():
        arm, passing = measure.headline_arm({name: k.result("headline", i, s.PATHS) for name, i in x.items()})
        k.log(f"[headline] {y}: headline arm {arm or 'none (no arm passes the condition)'}; passing: {', '.join(passing) or '—'}")


PARAMETERS = ("HISTORY", "CAL", "HEADLINE", "PATHS", "MOVE_MIN", "MOVE_GRID", "STOCK_LEAD_DAYS", "ALPHA_GRID", "P_GRID", "H_GRID",
              "MAX_SWAPS")


def _arm_record(k: Runner, i: Job, side_measures: dict) -> dict:
    x = k.result("headline", i, s.PATHS)
    years = sorted({p.start.year for p in k.chunks["headline"]})
    return {"setting": dataclasses.asdict(i.setting), "digest": x.digest, "breakdown": x.breakdown, "working": x.working,
            "years": {year: {"breakdown": a.breakdown, "working": a.working} for year in years for a in [k.result("headline", i, s.PATHS, year)]},
            "nights": measure.night_records(x.nights), "moving_hours": moving.hours(x.nights), "decisions": x.decisions, "decision_hours": _decision_hours(x.decisions),
            **side_measures}


def block_measure(k: Runner) -> None:
    jobs = _headline_jobs(k)
    results = {y: {name: k.result("headline", i, s.PATHS) for name, i in x.items()} for y, x in jobs.items()}
    published = _check_published(k, {y: x["S0"] for y, x in results.items()})
    for x in jobs.values():
        for i in x.values():
            k._integrity("headline", i)
    files = {i.slotting: k._slotting("headline", i) for x in jobs.values() for i in x.values()}
    context_file = k._context_file("headline", None)
    sides = k._run("measure side", [(name, 1.0, (side_job, context_file, y)) for name, y in files.items()])
    headline = {}
    for y, x in results.items():
        arm, passing = measure.headline_arm(x)
        headline[y] = {"arm": arm, "passing": passing, "condition": {name: dataclasses.asdict(measure.condition(a.breakdown, x["S0"].breakdown)) for name, a in x.items()}}
    chunks = k.chunks["headline"]
    by_day = k._run("measure day", [(p.name, float(len(p.days)), (story.day_hours, p, files[jobs["F"]["S0"].slotting], "F", k.read)) for p in chunks])
    hours_by_day = pd.Series([x for p in chunks for x in by_day[p.name]], index=pd.DatetimeIndex([g for p in chunks for g in p.days]))
    told = {y: dict.fromkeys((*story.DEMO_ARMS, headline[y]["arm"] or "S4")) for y in jobs}
    h = k._run("measure story", [("story", 1.0, (story_job, context_file, {y: {name: files[jobs[y][name].slotting] for name in x} for y, x in told.items()},
                                                 hours_by_day, k.names, k.read))])["story"]
    demo, demo_summary = h.pop("demo")
    for y, x in demo["arms"].items():
        for name, z in x.items():
            r = results[y][name].breakdown[0]
            z |= {"headline_late": {"store": r["missed_cutoff_store"], "online": r["missed_cutoff_online"]}, "passed": name == "S0" or name in headline[y]["passing"]}
    k.fresh()
    pchunk.write_json({**demo, "key": k._json_key("run")}, k.folder / "demo.json", indent_=None)  # the report tests both files
    k._write_json("run", {
        "keys": k.keys,
        "parameters": {name: getattr(s, name) for name in PARAMETERS},
        "window": {"headline": {"days": k._days("headline"), **k.lines("headline")}},
        "search": k._json("search"), "calibration": k.calibration(),
        "arms": {y: {name: _arm_record(k, i, sides[i.slotting]) for name, i in x.items()} for y, x in jobs.items()},
        "headline": headline,
        "published": published, **h, "demo": demo_summary,
    })
    k.log(f"[measure] run.json and demo.json ({(k.folder / 'demo.json').stat().st_size / 1024:.0f} KB) written; headline arm " + ", ".join(f"{y}: {x['arm']}" for y, x in headline.items()))


BLOCKS = {"search": block_search, "calibrate": block_calibrate, "headline": block_headline, "measure": block_measure}


def main(argv: list[str] | None = None) -> int:
    a = argparse.ArgumentParser(prog="python -m warehouse_slotting.runner", description=__doc__.split("\n")[0])
    a.add_argument("blocks", nargs="+", choices=list(BLOCKS))
    a.add_argument("--workers", type=int, default=WORKERS)
    a.add_argument("--folder", type=Path, default=OUTPUT)
    a = a.parse_args(argv)
    log = pr.Log(a.folder / "run.log")
    k = Runner(a.folder, a.workers, log=log)
    log(f"run: {' '.join(a.blocks)}; {a.workers} workers; pid {os.getpid()}; key slotting {k.keys['slotting']}, measurement {k.keys['measurement']}")
    for name in a.blocks:
        start = time.time()
        try:
            k.fresh()
            BLOCKS[name](k)
        except Exception as e:
            log(f"[{name}] ERROR: {type(e).__name__}: {e}\n{traceback.format_exc()}run stopped")
            return 1
        log(f"[{name}] done: {(time.time() - start) / 60:.1f} min; main process peak memory {pr.peak_memory_mb():.0f} MB")
    log("run finished")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
