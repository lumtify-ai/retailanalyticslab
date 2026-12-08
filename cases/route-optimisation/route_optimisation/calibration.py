"""Calibration: an arm's settings are chosen on the calibration Mondays (2023) only, on path 0 only.

`calibrate` builds the plan with every setting of the grid (`arm.grid()`), passes it through the plan check and
measures it with the setup's measurer (`CalibrationSetup.measure0`). The candidates are the settings with
`capacity_breaches = driver_breaches = 0` and a late count not above Lumoda's (`lumoda_late0`); the lowest TRY
is chosen, at a TRY tie (within `EPS`) the larger safety margin. If there is no candidate, the one with the
fewest lates (at a tie the lower TRY, then the larger margin) returns with `passed = False`; the report says so.

Calibration cannot see the headline (Review Focus 2): the setup's input is the calibration days only, the
measurer is an argument and is bound to path 0 (`runner.calibration_setup`). This module imports neither the
measurement engine, nor the hidden truth, nor any function that takes a path.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd

from . import plan_check
from .arms import Arm
from .constants import EPS
from .inputs import ArmInput
from .settings import Settings

TABLE_COLUMNS = ("identity", "margin_min", "driving_margin", "savings_lambda", "cost_try", "cost_routed_try",
                 "cost_part_load_try", "trips", "hired_trips", "late", "late_routed", "pushed",
                 "capacity_breaches", "driver_breaches", "candidate")


@dataclass(frozen=True, eq=False)
class CalibrationSetup:
    inputs: ArmInput                         # the calibration days only
    measure0: Callable[[pd.DataFrame], Any]  # plan -> measurement on path 0 (`late` in its `summary`)
    lumoda_late0: int                        # Lumoda's (K0) late count with the same measurer


@dataclass(frozen=True, eq=False)
class CalibrationResult:
    settings: Settings
    table: pd.DataFrame  # one row per setting, `TABLE_COLUMNS`, in grid order
    passed: bool         # there was at least one candidate


def choose(table: pd.DataFrame) -> tuple[int, bool]:
    """The position of the chosen row and `passed` (the module note's rule)."""
    cand = table[table.candidate]
    if len(cand):
        cheap = cand[cand.cost_try <= cand.cost_try.min() + EPS]
        return int(cheap.margin_min.idxmax()), True
    few = table[table.late == table.late.min()]
    few = few[few.cost_try <= few.cost_try.min() + EPS]
    return int(few.margin_min.idxmax()), False


def calibrate(arm: Arm, setup: CalibrationSetup) -> CalibrationResult:
    """The arm's calibration setting from its grid (module note)."""
    grid = list(arm.grid())
    if not grid:
        raise ValueError(f"{arm.name}: empty grid")
    rows = []
    for a in grid:
        plan = arm.plan(setup.inputs, a)
        plan_check.check_plan(plan, setup.inputs)
        s = setup.measure0(plan).summary
        candidate = (s["capacity_breaches"] == 0 and s["driver_breaches"] == 0 and s["late"] <= setup.lumoda_late0)
        rows.append((a.identity, a.margin_min, a.driving_margin, a.savings_lambda, float(s["cost_try"]),
                     float(s["cost_routed_try"]), float(s["cost_part_load_try"]), int(s["trips"]),
                     int(s["hired_trips"]), int(s["late"]), int(s["late_routed"]), int(s["pushed"]),
                     int(s["capacity_breaches"]), int(s["driver_breaches"]), bool(candidate)))
    table = pd.DataFrame(rows, columns=list(TABLE_COLUMNS))
    i, passed = choose(table)
    return CalibrationResult(settings=grid[i], table=table, passed=passed)
