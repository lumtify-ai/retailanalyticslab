"""Two extra measurements that run after the headline. Neither selects a setting or the headline.

**Decomposition.** `arrival.FULL_CART`, with K5's chosen setting: how much of the saving comes from the full cart and the
cutoff schedule, and how much from proximity and local search? Path 0 in 2023, paths 0–4 in the headline window.

**Work after the last shift.** The stored `started_after_hours` is only the duration of tours that START at or after the end
of the last shift. The last wave of K4 and K5 closes one minute before that end: a tour that starts at that moment runs on
after the shift but is not counted. Here the tours of `PLANS` are measured again and counted (`working`):

- `worked_after_hours`: the part of the tours that falls after the end of the last shift; `started_before_hours`: the part
  of that from tours that started before the end; `last_wave_hours`: the part of that from tours released one minute before
  the end or later (`None` in a plan without `not_before_min`);
- `own_shift_overrun_hours`: the part of the tours that falls after the end of the picker's own shift.

The new measurement must equal the stored one: the plan digests and breakdowns of K0, K4 and K5 are compared exactly
with those in `output/measurement`, and those of the plain cutoff with `output/added_later`; if they differ, the run stops.

**The choice.** Calibration's cost counts after-shift work with the old measure. The cost only decides between candidates the
lateness rule treats as equal; those candidates are also priced with the two new measures in 2023 on path 0, and whether the
choice changes is recorded.

Measurements go to `output/decomposition/<key>/<window>/<chunk>/<plan>.json`, the result to `output/decomposition.json`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from . import calibration, measure, chunk
from . import constants as s
from .engine import shift_roster
from .setting import Setting
from .arrival import FULL_CART
from .inputs import last_shift_end
from .arms import ARMS, Arm
from .priority import RULES

if TYPE_CHECKING:
    from .runner import Runner

FULL = FULL_CART.name
PLANS = ("K0", "K4", "K5", "plain_cutoff", FULL)
MEASURES = ("worked_after_hours", "own_shift_overrun_hours")  # the two measures the choice is priced with again


@dataclass(frozen=True)
class Job:
    """A plan and the paths to measure. `batches`: the arm whose stored batching is used."""
    name: str
    arm: str
    setting: Setting
    paths: tuple[int, ...]

    @property
    def planner(self) -> Arm:
        return {FULL: FULL_CART, **RULES}.get(self.arm) or ARMS[self.arm]

    @property
    def batches(self) -> str:
        return "K5" if self.arm in RULES else self.arm


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


def working(tour: pd.DataFrame, shift: pd.DataFrame, picker: pd.DataFrame) -> dict:
    """The additive hours of the module docstring. `tour`: the engine's tour table, with the plan's `not_before_min` if any."""
    week = tour.date.dt.dayofweek
    last = last_shift_end(shift)[week.to_numpy()]
    roster = shift_roster(shift, picker).set_index(["weekday", "picker_id"]).end_min
    own = roster.reindex(pd.MultiIndex.from_arrays([week, tour.picker_id.astype(object)])).to_numpy(float)
    if np.isnan(own).any():
        raise ValueError("a picker who is not on the roster")
    start, end = tour.start_min.to_numpy(), tour.end_min.to_numpy()

    def beyond(limit):
        return np.maximum(end - np.maximum(start, limit), 0) / 60
    after = beyond(last)
    return {"worked_after_hours": float(after.sum()), "started_before_hours": float(after[start < last].sum()),
            "last_wave_hours": float(after[tour.not_before_min.to_numpy() >= last - 1].sum()) if "not_before_min" in tour else None,
            "own_shift_overrun_hours": float(beyond(own).sum())}


def add_up(x: Sequence[Mapping]) -> dict:
    return {a: None if x[0][a] is None else float(sum(o[a] for o in x)) for a in x[0]}


def chunk_job(p: chunk.Chunk, jobs: Sequence[Job], d: dict, folder: Path, batch_file: Path, read: chunk.Read) -> None:
    data, g = chunk.chunk_input(p, read)
    batches = chunk.BatchLedger(batch_file)
    for i in jobs:
        plan = chunk.chunk_plan(i.planner, i.setting, p, g, d, batches.batcher(i.batches))
        if batches.dirty:
            raise RuntimeError(f"{p.name} {i.name}: stored batches are missing")
        pv = chunk.plan_data(data, plan, p, s.SORTING_SEC)
        release_at = plan.drop_duplicates(["date", "tour_no"])[["date", "tour_no", "not_before_min"]] if "not_before_min" in plan else None
        breakdown, worked = {}, {}
        for path in i.paths:
            a = measure.detailed(plan, pv, path)
            tour = a.tour if release_at is None else a.tour.merge(release_at, on=["date", "tour_no"], validate="1:1")
            breakdown[path], worked[path] = a.breakdown, working(tour, g.shift, g.picker)
        chunk.write_json({"plan": chunk.plan_digest(plan), "lines": len(plan), "line_digest": chunk.line_digest(plan),
                          "breakdown": breakdown, "working": worked}, folder / f"{i.name}.json", indent_=None)


class _Measurements:
    """Measurements of `jobs` in a window: runs the missing ones, reads the stored ones, checks the known plans."""

    def __init__(self, k: Runner, window: str, jobs: Sequence[Job]):
        self.k, self.window, self.jobs = k, window, {i.name: i for i in jobs}
        root = k.folder / "decomposition" / k.decomposition_key / window
        d, queue = k.ledger(window)["chunks"], []
        for p in k.chunks[window]:
            missing = [i for i in jobs if not (root / p.name / f"{i.name}.json").exists()]
            if missing:
                batch = k.folder / "batches" / k.batch_key / window / f"{p.name}.npz"
                queue.append((p.name, d[p.name]["online"], (chunk_job, p, missing, {"chunks": {p.name: d[p.name]}}, root / p.name, batch, k.read)))
        k.log(f"[decomposition] {window}: {', '.join(self.jobs)}; " + (f"measurements missing in {len(queue)} chunks" if queue else "all cached"))
        if queue:
            k._run("decomposition", queue)
        self.file_ = {name: {p.name: json.loads((root / p.name / f"{name}.json").read_text(encoding="utf-8")) for p in k.chunks[window]}
                      for name in self.jobs}
        for name, i in self.jobs.items():
            self._check(i, d)

    def _check(self, i: Job, d: dict) -> None:
        """Every order line of the window is in the plan once; the stored plan and breakdowns equal the new measurement."""
        x = self.file_[i.name]
        for a in ("lines", "line_digest"):
            if (sum(o[a] for o in x.values()) - sum(p[a] for p in d.values())) % 2**64:
                raise RuntimeError(f"{self.window} {i.name}: the window's order lines are not in the plan exactly once ({a})")
        for p in self.k.chunks[self.window]:
            if i.arm in ARMS:
                old = self.k._measurement(self.k._folder(self.window, p) / chunk.ArmJob(i.arm, i.setting, ()).file_)
                if old["plan"] != x[p.name]["plan"]:
                    raise RuntimeError(f"{self.window} {p.name} {i.name}: the plan is not the stored one")
            elif i.arm in RULES:
                y = self.k.folder / "added_later" / self.k.added_later_key / self.window / p.name / f"{i.arm}.json"
                old = json.loads(y.read_text(encoding="utf-8"))
            else:
                continue
            for path in i.paths:
                if old["measurement"][chunk.measurement_name(path, s.SORTING_SEC)] != x[p.name]["breakdown"][str(path)]:
                    raise RuntimeError(f"{self.window} {p.name} {i.name} path {path}: the measurement is not the stored one")

    def _choose(self, name: str, field_: str, path: int, year: int | None) -> list[dict]:
        return [self.file_[name][p.name][field_][str(path)] for p in self.k.chunks[self.window] if year is None or p.start.year == year]

    def breakdown(self, name: str, year: int | None = None) -> dict[int, dict]:
        return {y: measure.add_up(self._choose(name, "breakdown", y, year)) for y in self.jobs[name].paths}

    def working(self, name: str, year: int | None = None) -> dict[int, dict]:
        return {y: add_up(self._choose(name, "working", y, year)) for y in self.jobs[name].paths}

    def plans(self) -> dict[str, dict]:
        def rows(x):
            return {"lines": sum(o["lines"] for o in x), "line_digest": sum(o["line_digest"] for o in x) % 2**64}
        return {"ledger": rows(self.k.ledger(self.window)["chunks"].values())} | {name: rows(x.values()) for name, x in self.file_.items()}


# ---------------------------------------------------------------------------
# Checking the choice with the new measure
# ---------------------------------------------------------------------------


def candidates(t: pd.DataFrame) -> list[int]:
    """The rows among which `calibration.choice` decides by cost: those that hold the margin, or else those with the smallest larger ratio."""
    big = np.maximum(t.ratio_store.to_numpy(float), t.ratio_online.to_numpy(float))
    held = big <= s.LATE_MARGIN
    return np.flatnonzero(held if held.any() else big == big.min()).tolist()


def choose_again(t: pd.DataFrame, hours_by_row: Mapping[int, Mapping]) -> dict:
    """Cost of the candidates under the two new measures, and the chosen row. `hours_by_row`: candidate row -> `working`; empty for a single candidate."""
    candidate = candidates(t)
    result = {"candidate": candidate, "old": {"position": calibration.choice(t)[0], "cost": [float(t.cost[i]) for i in candidate]}}
    for measure_name in MEASURES if len(candidate) > 1 else ():
        cost = t.cost.to_numpy(float, copy=True)
        for i in candidate:
            cost[i] = t.hours[i] + (s.OVERTIME_FACTOR - 1) * hours_by_row[i][measure_name]
        result[measure_name] = {"position": calibration.choice(t.assign(cost=cost))[0], "cost": cost[candidate].tolist()}
    return result


def block(k: Runner) -> None:
    settings, k5 = k.settings(), k.settings()["K5"]
    tables = {name: pd.DataFrame(x["table"]) for name, x in k.calibration()["arms"].items() if name != "K5"}
    tables["rule"] = pd.DataFrame(k._json("added_later")["choice"]["table"])
    tables = {name: t.fillna({"ratio_store": np.inf, "ratio_online": np.inf}) for name, t in tables.items()}

    def job(name, paths):
        arm = name if name in ARMS or name in RULES else FULL
        return Job(name, arm, settings[name] if name in ARMS else k5, tuple(paths))

    candidate_jobs = {}  # (table, row) -> job; only in tables with more than one candidate
    for name, t in tables.items():
        if len(i := candidates(t)) > 1:
            for j in i:
                candidate_jobs[name, j] = (Job(f"{name}_{t.identity[j]}", name, ARMS[name].grid()[j], (0,)) if name in ARMS
                                           else Job(t.rule[j], t.rule[j] if t.rule[j] != "current" else "K5", k5, (0,)))
    single = {i.name: i for i in [*(job(name, (0,)) for name in PLANS), *candidate_jobs.values()]}
    cal = _Measurements(k, "cal", list(single.values()))
    choice = {name: choose_again(t, {j: cal.working(i.name)[0] for (x, j), i in candidate_jobs.items() if x == name}) for name, t in tables.items()}
    for name, x in choice.items():
        k.log(f"[decomposition] {name}: {len(x['candidate'])} candidates; choice " + (
            "the same" if all(x[o]["position"] == x["old"]["position"] for o in MEASURES if o in x) else "CHANGES"))
    head = _Measurements(k, "headline", [job(name, s.PATHS) for name in PLANS])
    years = sorted({p.start.year for p in k.chunks["headline"]})
    chunk.write_json({
        "key": k._json_key("decomposition"),
        "full_cart": {"cal": cal.breakdown(FULL), "years": {year: head.breakdown(FULL, year) for year in years}},
        "working": {name: {"cal": cal.working(name), "years": {year: head.working(name, year) for year in years}} for name in PLANS},
        "choice": choice,
        "plans": {"cal": cal.plans(), "headline": head.plans()},
    }, k.folder / "decomposition.json")
