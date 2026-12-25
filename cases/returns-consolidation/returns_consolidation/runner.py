"""The runner: measures the arms and stores them; chooses K and the headline arm, and collects `run.json`.

    cd cases/returns-consolidation
    python -m returns_consolidation.runner calibrate headline slotting measure

The blocks, in this order:

- `calibrate`: calibration window, path 0. R0–R3 and the whole K grid of R4 → `output/calibration.json`: the chosen K, the chosen headline arm, the K that
  would be chosen if sorting grew with the open cartons (information). After the choice, with that K, the large carton controls (`LARGE`): written, but they do
  not enter the choice. It does not see the returns of the headline window.
- `headline`: R0 first; if it does not give the total of the published record the run stops. Then every arm with the chosen K, R4 with every K of the grid and
  of the sensitivity, and once the hours of checking and packing on the paths.
- `slotting`: the S2 slotting of the Warehouse Slotting case (`slotting_s2`) is built, and R0–R4 and the large carton controls are measured in it; R4 once more
  with the number of occupied aisles there (`K_S2`).
- `measure`: measures no arm; draws the other facts of the report (`story`: the summaries of cartons and trips, the discovery, the scene) and adds up what is
  stored → `output/run.json`.

**Storage.** One file per arm, K, window and slotting: `output/measurement/<key>/<window>/<slotting>/<arm>_K<k>.json` (`measure.Measurement`; `<arm>.json`
for an arm without K). The key is a digest of the arm, measure and job (`jobs`) code, the engine and the data (`keys`): if one of them changes, the old files
are not read. Files are written under a temporary name and put in place; a run that was killed carries on with the same command. An error stops the run: it is
logged, exit code 1. The process pool, the log and the digests are the picking case's (`warehouse_picking.runner`).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pandas as pd
from warehouse_picking import runner as pr
from warehouse_picking.chunk import write_json
from warehouse_slotting import runner as sr
from warehouse_slotting.story import product_names

from . import constants as s
from . import engine, measure, selection, slotting_s2, story
from .arms import ARMS
from .engine import CART_VOLUME_DM3, CLOSING_SEC, WALK_SPEED, LogisticsData
from .jobs import WINDOWS, measurement_job, processing_job, read, s2_job
from .measure import Measurement, total

OUTPUT = Path(__file__).resolve().parents[1] / "output"
WORKERS = 4
LADDER = ("R0", *selection.ARM_CANDIDATES)
LARGE = tuple(f"{name}_large" for name in LADDER)  # the ladder with the Large carton: measured in every window and slotting, not a candidate
PARAMETERS = ("CAL", "HEADLINE", "K_GRID", "K_SENSITIVITY", "DENSITY_DAYS", "SORTING_SEC", "SEARCHING_SEC", "GROWING_SORTING",
              "DIRECT_CLOSING_SEC", "STOP_SEC", "TIE_SHARE", "K_S2")

Place = tuple[str, int | None]  # arm, K


def keys(data_identity: str | None = None) -> dict[str, str]:
    """Freshness keys: the stored measurements (`measurement`), the S2 slotting (`s2`), the facts of the story, `calibration.json` and `run.json`.
    `data_identity` is the `meta.json` of the layer unless given."""
    own = "returns_consolidation"
    measurement = pr._joined(pr._digest(own, [*s.ARM_MODULES, "measure", "jobs"]), engine.measurement_identity(), pr.keys(data_identity)["data"])
    # its window is in `constants`; which tables S2 reads is chosen by `warehouse_slotting.runner.read_all` and the `warehouse_picking.measure.read_window` it calls
    s2 = pr._joined(sr.keys(data_identity)["slotting"], pr._digest("warehouse_slotting", ["runner"]), pr._digest("warehouse_picking", ["measure"]),
                    pr._digest(own, ["slotting_s2", "jobs", "constants"]))
    story_ = pr._joined(measurement, s2, pr._digest(own, ["story"]), pr._digest("warehouse_slotting", ["story"]))  # the latter: `product_names`
    calibration = pr._joined(measurement, pr._digest(own, ["selection", "runner"]))
    return {"measurement": measurement, "s2": s2, "story": story_, "calibration": calibration, "run": pr._joined(calibration, story_)}


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _read_json(y: Path) -> dict:
    return json.loads(y.read_text(encoding="utf-8"))


class Runner:
    """With `workers` 0 the jobs run in this process (tests). `read` gives the layer, `s2` the other slotting, `published` the hours R0 must give in the window,
    `names` the names of the products; with `published` `None` there is no comparison."""

    def __init__(self, folder: Path = OUTPUT, workers: int = WORKERS, read: Callable[[], LogisticsData] = read,
                 s2: Callable = slotting_s2.build, published: Callable | None = engine.published_hours, data_identity: str | None = None,
                 windows: dict | None = None, log: Callable[[str], None] = lambda text: None,
                 names: Callable[[], pd.DataFrame] = product_names):
        self.folder, self.workers, self.read, self.s2, self.published, self.log = Path(folder), workers, read, s2, published, log
        self.windows, self.data_identity, self.names = windows or WINDOWS, data_identity, names
        self.keys = keys(data_identity)

    def fresh(self) -> None:
        """Stops if the code or the data changed after the run started: the workers read the modules from disk again, and their results would be written under the
        old key."""
        if keys(self.data_identity) != self.keys:
            raise RuntimeError("the code or the data changed while the run was going on; start the run again")

    def run(self, block: str, jobs: Sequence[tuple[Path, Callable, tuple]]) -> None:
        """(the file that exists when it is done, function, its inputs): runs the jobs whose file is missing in the picking case's pool."""
        self.fresh()
        missing = [(y.stem, 1.0, (f, *args)) for y, f, args in jobs if not y.exists()]
        self.log(f"[{block}] {len(jobs)} jobs, {len(missing)} missing")
        if missing:
            pr.Runner._run(self, block, missing)  # it reads only `workers` and `log` of `self`
            self.fresh()

    # --- measurements ---

    @property
    def s2_table(self) -> Path:
        return self.folder / "slotting" / f"s2-{self.keys['s2']}.parquet"

    def _file(self, window: str, name: str, s2: bool = False) -> Path:
        return self.folder / "measurement" / self.keys["measurement"] / window / (self.s2_table.stem if s2 else "lumoda") / f"{name}.json"

    def _measurement_file(self, window: str, place: Place, s2: bool) -> Path:
        arm, K = place
        return self._file(window, f"{arm}_K{K}" if ARMS[arm].zoned else arm, s2)

    def measure(self, block: str, window: str, places: Sequence[Place], s2: bool = False) -> dict[Place, Measurement]:
        """Measures the missing ones, reads them all."""
        self.run(block, list({y: (y, measurement_job, (self.read, self.windows[window], self.s2_table if s2 else None, *place, y))
                              for place in places for y in [self._measurement_file(window, place, s2)]}.values()))
        return self.read_measurements(window, places, s2)

    def read_measurements(self, window: str, places: Sequence[Place], s2: bool = False) -> dict[Place, Measurement]:
        """The stored measurements; a missing one is a `FileNotFoundError`."""
        return {place: Measurement(**_read_json(self._measurement_file(window, place, s2))) for place in places}

    # --- the files of the blocks ---

    def write(self, name: str, d: dict) -> None:
        self.fresh()
        write_json({"key": self.keys[name], **d}, self.folder / f"{name}.json")

    def calibration(self) -> dict:
        """`output/calibration.json`; `FileNotFoundError` if missing, `ValueError` if written with other code or data."""
        y = self.folder / "calibration.json"
        if not y.exists():
            raise FileNotFoundError(f"{y} is missing: the `calibrate` block comes first")
        if (d := _read_json(y))["key"] != self.keys["calibration"]:
            raise ValueError(f"{y} was written with other code or data: `calibrate` must be run again")
        return d


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------


def _slotting_places(K: int) -> list[Place]:
    return [*((name, K) for name in (*LADDER, *LARGE)), ("R4", s.K_S2)]


def _finding(o: Mapping[str, Measurement]) -> dict[str, float | None]:
    """The lead of the large carton with the cart (R2_large) ends if finding an item in the carton takes this many seconds longer per unit. R4_day is measured in the
    headline only."""
    return {name: measure.finding_break_even(o["R2_large"], o[name]) for name in ("R1", "R2", "R3", "R4", "R4_day", "R4_large") if name in o}


def _k_places() -> list[Place]:
    return [("R4", K) for K in (*s.K_GRID, *s.K_SENSITIVITY)]


def _check_published(k: Runner, r0: Measurement) -> dict | None:
    if k.published is None:
        return None
    x = {"hours": total(r0), "published": k.published(k.windows["headline"])}
    if abs(x["hours"] - x["published"]) > 1e-9 * x["published"]:
        raise RuntimeError(f"R0's total is {x['hours']} hours, that of the published record {x['published']}")
    return x


def block_calibrate(k: Runner) -> None:
    grid = [("R4", K) for K in s.K_GRID]
    o = k.measure("calibrate", "cal", [*((name, None) for name in LADDER if name != "R4"), *grid])
    K_totals = {K: total(o[name, K]) for name, K in grid}
    K_growing = {K: total(o[name, K], sorting_sec=selection.growing_sorting_sec(o[name, K])) for name, K in grid}
    K = selection.choose_k(K_totals)
    totals = {name: total(o[name, K if name == "R4" else None]) for name in LADDER}
    chosen = {"K": K, "arm": selection.choose_arm(totals), "K_growing": selection.choose_k(K_growing)}
    control = {name: x for (name, _), x in k.measure("calibrate large", "cal", [(name, K) for name in LARGE]).items()}
    k.write("calibration", {"window": k.windows["cal"], "chosen": chosen, "total": totals, "K_totals": K_totals,
                            "K_growing_totals": K_growing, "arms": {name: dataclasses.asdict(x) for (name, _), x in o.items() if name != "R4"},
                            "K": {K: dataclasses.asdict(o[name, K]) for name, K in grid},
                            "control": {name: dataclasses.asdict(x) for name, x in control.items()},
                            "control_totals": {name: total(x) for name, x in control.items()}})
    k.log(f"[calibrate] K = {K} (if sorting grows {chosen['K_growing']}); headline arm {chosen['arm']}; "
          + ", ".join(f"{name} {t:.1f}" for name, t in totals.items())
          + "; not in the choice: " + ", ".join(f"{name} {total(x):.1f}" for name, x in control.items()))


def block_headline(k: Runner) -> None:
    K = k.calibration()["chosen"]["K"]
    _check_published(k, k.measure("headline R0", "headline", [("R0", K)])["R0", K])
    k.run("headline paths", [(y := k._file("headline", "processing_by_path"), processing_job, (k.read, k.windows["headline"], y))])
    o = k.measure("headline", "headline", [*((name, K) for name in ARMS), *_k_places()])
    k.log("[headline] " + ", ".join(f"{name} {total(o[name, K]):.1f}" for name in LADDER))


def block_slotting(k: Runner) -> None:
    K = k.calibration()["chosen"]["K"]
    y = k.s2_table
    k.run("slotting build", [(y.with_suffix(".json"), s2_job, (k.s2, k.read, k.windows["headline"], y))])
    o = k.measure("slotting", "headline", _slotting_places(K), s2=True)
    k.log("[slotting] " + ", ".join(f"{name}{'' if K_ == K else f' K{K_}'} {total(x):.1f}" for (name, K_), x in o.items()))


def full_weeks(window) -> list[str]:
    """The Mondays of the weeks with all seven days in the window, as the keys of `Measurement.weekly`."""
    start, end = map(pd.Timestamp, window)
    return list(pd.date_range(start, end - pd.Timedelta(6, "D"), freq="W-MON").strftime("%Y-%m-%d"))


def _story(k: Runner, K: int) -> dict:
    """The discovery, the scene and the summary of cartons and trips per arm (`story`); stored like the measurements."""
    window = k.windows["headline"]

    def file(name: str) -> Path:
        return k.folder / "story" / k.keys["story"] / f"{name}_K{K}.json"
    k.run("measure story", [(file("scene"), story.scene_job, (k.read, window, K, k.s2_table, k.names, file("scene"))),
                            *((file(name), story.summary_job, (k.read, window, name, K, file(name))) for name in story.SUMMARY_ARMS)])
    return {**_read_json(file("scene")), "summary": {name: _read_json(file(name)) for name in story.SUMMARY_ARMS}}


def block_measure(k: Runner) -> None:
    cal = k.calibration()
    K, window = cal["chosen"]["K"], k.windows["headline"]
    o = {name: x for (name, _), x in k.read_measurements("headline", [(name, K) for name in ARMS]).items()}
    grid = {K_: x for (_, K_), x in k.read_measurements("headline", _k_places()).items()}
    s2_o = k.read_measurements("headline", _slotting_places(K), s2=True)
    s2 = {name: s2_o[name, K] for name in (*LADDER, *LARGE)}
    ladder = {name: o[name] for name in LADDER}
    cal_o = {name: Measurement(**x) for name, x in (cal["arms"] | {"R4": cal["K"][str(K)]} | cal["control"]).items()}
    finding = {"cal": _finding(cal_o), "headline": _finding(o), "s2": _finding(s2)}
    tie, reasons = selection.tie(o)
    record = dataclasses.asdict
    k.write("run", {
        "keys": k.keys,
        "parameters": {name: getattr(s, name) for name in PARAMETERS}
        | {"CLOSING_SEC": CLOSING_SEC, "CART_VOLUME_DM3": CART_VOLUME_DM3, "WALK_SPEED": WALK_SPEED},
        "window": {"start": window[0], "end": window[1], "days": len(pd.date_range(*window)), "full_weeks": full_weeks(window)},
        "published": _check_published(k, o["R0"]),
        "calibration": cal,
        "processing_by_path": _read_json(k._file("headline", "processing_by_path")),
        "total": {name: total(x) for name, x in o.items() if x.sorted_units is not None},
        "sensitivities": selection.sensitivities(ladder),
        "tie": {"tie": tie, "reasons": reasons},
        "finding_break_even": finding,
        "story": _story(k, K),
        "arms": {name: record(x) for name, x in o.items()},
        "K": {K_: record(x) for K_, x in grid.items()},
        "s2": {**_read_json(k.s2_table.with_suffix(".json")), "arms": {name: record(x) for name, x in s2.items()},
               "K": {s.K_S2: record(s2_o["R4", s.K_S2])}},
    })
    k.log(f"[measure] run.json; K {K}, arm {cal['chosen']['arm']}; " + (f"tie: {', '.join(reasons)}" if tie else "no tie"))


BLOCKS = {"calibrate": block_calibrate, "headline": block_headline, "slotting": block_slotting, "measure": block_measure}


def main(argv: list[str] | None = None) -> int:
    a = argparse.ArgumentParser(prog="python -m returns_consolidation.runner", description=__doc__.split("\n")[0])
    a.add_argument("blocks", nargs="+", choices=list(BLOCKS))
    a.add_argument("--workers", type=int, default=WORKERS)
    a.add_argument("--folder", type=Path, default=OUTPUT)
    a = a.parse_args(argv)
    log = pr.Log(a.folder / "run.log")
    k = Runner(a.folder, a.workers, log=log)
    log(f"run: {' '.join(a.blocks)}; {a.workers} workers; pid {os.getpid()}; key {k.keys['measurement']}")
    for name in a.blocks:
        start = time.time()
        try:
            BLOCKS[name](k)
        except Exception as e:
            log(f"[{name}] ERROR: {type(e).__name__}: {e}\n{traceback.format_exc()}the run stopped")
            return 1
        log(f"[{name}] done: {(time.time() - start) / 60:.1f} min; peak memory of the main process {pr.peak_memory_mb():.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
