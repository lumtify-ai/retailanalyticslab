"""The recommended combination: the tours of the full-cart arm, with plain cutoff priority in the queue. It selects neither a setting nor the headline.

The second half of the `decomposition` block. The tours are the same as those of `arrival.FULL_CART` (K5's setting and waves,
arrival order within a wave); only the rule for a picker who becomes free is `priority.RULES["plain_cutoff"]`. Both were tried
after the headline had been seen. The same measurements: path 0 in 2023, paths 0–4 in the headline window, years apart.

A separate module and a separate key: the stored measurements of `decomposition` do not go stale with this addition.
Measurements go to `output/decomposition/<combination key>/`, the result to `output/combination.json`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pandas as pd

from . import decomposition, chunk
from . import constants as s
from .setting import Setting
from .arrival import arrival_batches
from .inputs import ArmInput
from .arms import FunctionArm, Arm
from .priority import RULES
from .proximity import Batcher

if TYPE_CHECKING:
    from .runner import Runner


def _plan(g: ArmInput, setting: Setting, batcher: Batcher | None = None) -> pd.DataFrame:
    return RULES["plain_cutoff"].plan(g, setting, batcher or arrival_batches)


FULL_PLAIN = FunctionArm("full_plain", _plan)
NAME = FULL_PLAIN.name


@dataclass(frozen=True)
class Job(decomposition.Job):
    @property
    def planner(self) -> Arm:
        return FULL_PLAIN


def block(k: Runner) -> None:
    decomposition.block(k)
    own = copy.copy(k)
    own.decomposition_key = k.combination_key
    k5, years = k.settings()["K5"], sorted({p.start.year for p in k.chunks["headline"]})
    cal, head = (decomposition._Measurements(own, window, [Job(NAME, NAME, k5, paths)]) for window, paths in (("cal", (0,)), ("headline", tuple(s.PATHS))))
    chunk.write_json({
        "key": k._json_key("combination"),
        "measurement": {"cal": cal.breakdown(NAME), "years": {year: head.breakdown(NAME, year) for year in years}},
        "working": {"cal": cal.working(NAME), "years": {year: head.working(NAME, year) for year in years}},
        "plans": {"cal": cal.plans(), "headline": head.plans()},
    }, k.folder / "combination.json")
