"""The priority rules tried after the headline had been seen (`priority.RULES`). Not the headline, and does not change it.

When the long run finished it turned out that on busy Mondays K5 left the online orders waiting from the night behind
the store work. This block changes only the order of the queue, with the same setting and the same tours:

1. The three rules are measured in 2023, on path 0 only; one is chosen by calibration's own rule (`calibration.choice`).
2. The chosen rule is measured in the headline window on paths 0–4. `MEASURED_BEFORE` is measured even if not chosen: it
   had been measured once in the headline window before the choice, and the report does not hide its number. No other
   rule is measured in that window.

The plans are built from stored batches; the run stops if a new batching is needed, if `current` does not give K5's stored
plan, or if a rule's plan differs from it in anything but `priority`. The numbers of the current rule are K5's stored
measurements. Measurements go to `output/added_later/<key>/<window>/<chunk>/<rule>.json`, the result to
`output/added_later.json`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from . import calibration, measure, chunk
from . import constants as s
from .setting import Setting
from .priority import RULES

if TYPE_CHECKING:
    from .runner import Runner

CURRENT, MEASURED_BEFORE = "current", "night_first"


def chunk_job(p: chunk.Chunk, setting: Setting, k5_plan: str, rules: Sequence[str], paths: Sequence[int], d: dict, folder: Path,
              batch_file: Path, read: chunk.Read) -> None:
    """Plans and measurements of `rules` in the chunk. `k5_plan` is the digest of K5's stored plan."""
    data, g = chunk.chunk_input(p, read)
    batches = chunk.BatchLedger(batch_file)

    def make_plan(rule):
        plan = chunk.chunk_plan(RULES[rule], setting, p, g, d, batches.batcher("K5"))
        if batches.dirty:
            raise RuntimeError(f"{p.name}: stored batches are missing, the tours must be K5's")
        return plan, chunk.plan_digest(plan.drop(columns="priority"))

    k5, tours = make_plan(CURRENT)
    if chunk.plan_digest(k5) != k5_plan:
        raise RuntimeError(f"{p.name}: the current rule did not give K5's stored plan")
    for rule in rules:
        plan, own = make_plan(rule)
        if own != tours:
            raise RuntimeError(f"{p.name} {rule}: the plan may differ from K5's only in the priority column")
        pv = chunk.plan_data(data, plan, p, s.SORTING_SEC)
        chunk.write_json({"lines": len(plan), "line_digest": chunk.line_digest(plan), "tours": own, "k5_tours": tours,
                          "measurement": {chunk.measurement_name(y, s.SORTING_SEC): measure.detailed(plan, pv, y).breakdown for y in paths}},
                         folder / f"{rule}.json", indent_=None)


class _Measurements:
    """Measurements of the rules in a window: runs the missing ones, reads the stored ones."""

    def __init__(self, k: Runner, window: str, rules: Sequence[str], paths: Sequence[int]):
        self.k, self.window, self.setting, self.paths = k, window, k.settings()["K5"], paths
        self.rules = [name for name in rules if name != CURRENT]
        self.root = k.folder / "added_later" / k.added_later_key / window
        self.d = k.ledger(window)["chunks"]
        k5 = {p.name: k._measurement(k._folder(window, p) / chunk.ArmJob("K5", self.setting, ()).file_) for p in k.chunks[window]}
        queue = []
        for p in k.chunks[window]:
            missing = [name for name in self.rules if not (self.root / p.name / f"{name}.json").exists()]
            if missing:
                batch = k.folder / "batches" / k.batch_key / window / f"{p.name}.npz"
                queue.append((p.name, self.d[p.name]["online"], (chunk_job, p, self.setting, k5[p.name]["plan"], missing, paths,
                                                                 {"chunks": {p.name: self.d[p.name]}}, self.root / p.name, batch, k.read)))
        k.log(f"[added_later] {window}: {', '.join(self.rules)}; " + (f"measurements missing in {len(queue)} chunks" if queue else "all cached"))
        if queue:
            k._run("added_later", queue)
        self.file_ = {name: {p.name: json.loads((self.root / p.name / f"{name}.json").read_text(encoding="utf-8")) for p in k.chunks[window]}
                      for name in self.rules}

    def summary(self, rule: str, path: int, year: int | None = None) -> dict:
        if rule == CURRENT:
            return self.k.summary(self.window, "K5", self.setting, path, year=year)
        return measure.add_up([self.file_[rule][p.name]["measurement"][chunk.measurement_name(path, s.SORTING_SEC)] for p in self.k.chunks[self.window]
                               if year is None or p.start.year == year])

    def plans(self) -> dict[str, dict]:
        """Line count and digest of the ledger and of each rule; digest of the rule's and K5's tours (the plan without priority)."""
        def rows(x):
            return {"lines": sum(o["lines"] for o in x), "line_digest": sum(o["line_digest"] for o in x) % 2**64}

        def joined(x, field_):
            return hashlib.sha256("\0".join(o[field_] for o in x).encode()).hexdigest()[:16]
        result = {"ledger": rows(self.d.values())}
        for name, x in self.file_.items():
            result[name] = rows(x.values()) | {"tours": joined(x.values(), "tours"), "k5_tours": joined(x.values(), "k5_tours")}
        return result


def block(k: Runner) -> None:
    setting, lumoda = k.settings()["K5"], k.calibration()["lumoda"]
    cal = _Measurements(k, "cal", list(RULES), (0,))
    t: pd.DataFrame = calibration.table([(setting, cal.summary(name, 0)) for name in RULES], lumoda)
    i, held_ = calibration.choice(t)
    chosen = list(RULES)[i]
    k.log(f"[added_later] rule chosen in 2023: {chosen}; margin {'held' if held_ else 'NOT HELD'}")
    rules = list(dict.fromkeys((chosen, MEASURED_BEFORE)))
    head = _Measurements(k, "headline", rules, s.PATHS)
    years = sorted({p.start.year for p in k.chunks["headline"]})
    chunk.write_json({
        "key": k._json_key("added_later"),
        "choice": {"rule": chosen, "margin_held": held_,
                   "table": [{"rule": name, **r} for name, r in zip(RULES, t.replace(float("inf"), None).to_dict("records"))]},
        "headline": {name: {year: {y: head.summary(name, y, year) for y in s.PATHS} for year in years} for name in rules},
        "plans": {"cal": cal.plans(), "headline": head.plans()},
    }, k.folder / "added_later.json")
