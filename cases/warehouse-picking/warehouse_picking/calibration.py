"""The calibration's selection rule (written before the headline result).

Over an arm's grid, in the calibration window and on path 0 only: the cheapest of the settings whose late store and
late online orders are each at most `LATE_MARGIN` times Lumoda's. If there is no such setting, the one that minimises
the larger of the two ratios is chosen (the cheaper on ties) and marked "margin not held".

**The cost** is hours; the hours of the tours that start after the last shift has ended count `OVERTIME_FACTOR` times. Raw
hours treat overtime like normal time and would push work past the shift for a gain of one in a thousand. The cost only
decides between settings the lateness rule treats as equal; it does not come before lateness.

This module only looks at the numbers it is given: it imports nothing that reads a measurement or a path.
`runner.block_calibrate` ensures the numbers come from the calibration window only.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from .setting import Setting
from .constants import LATE_MARGIN, OVERTIME_FACTOR


def _ratio(arm: int, lumoda: int) -> float:
    """If Lumoda has no late orders, an arm with none is 0 and an arm with some is infinite."""
    if lumoda:
        return arm / lumoda
    return np.inf if arm else 0.0


def table(measurements: Sequence[tuple[Setting, Mapping]], lumoda: Mapping) -> pd.DataFrame:
    """One row per setting: its fields, identity, hours, after-shift hours, cost, the two late counts and their ratios."""
    return pd.DataFrame([{
        **dataclasses.asdict(a), "identity": a.identity, "hours": o["picker_hours"],
        "after_hours": o["started_after_hours"], "cost": o["picker_hours"] + (OVERTIME_FACTOR - 1) * o["started_after_hours"],
        "late_store": o["missed_cutoff_store"], "late_online": o["missed_cutoff_online"],
        "ratio_store": _ratio(o["missed_cutoff_store"], lumoda["missed_cutoff_store"]),
        "ratio_online": _ratio(o["missed_cutoff_online"], lumoda["missed_cutoff_online"])} for a, o in measurements])


def choice(t: pd.DataFrame) -> tuple[int, bool]:
    """Position of the chosen setting in the table, and whether the margin held (module docstring)."""
    big = np.maximum(t.ratio_store.to_numpy(), t.ratio_online.to_numpy())
    held = big <= LATE_MARGIN
    candidate = held if held.any() else big == big.min()
    return int(np.argmin(np.where(candidate, t.cost.to_numpy(), np.inf))), bool(held.any())
