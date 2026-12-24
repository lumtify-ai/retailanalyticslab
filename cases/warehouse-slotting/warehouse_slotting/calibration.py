"""The calibration's selection rule (written before the first calibration run).

Of the settings of a grid, those whose two late counts both stay at or below S0's; of these, the one with the fewest total hours (picking + moving). If
there is no such setting, the one whose larger ratio is the smallest is chosen and marked "condition not held". On ties the one that comes first in the
grid wins, both ways.

This module only looks at the numbers it is given: it imports nothing that knows a measurement, a path or a window. `runner.block_calibrate` ensures that
the numbers come from the calibration window only.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from warehouse_picking.calibration import _ratio

from .arms import SlottingSetting


def table(measurements: Sequence[tuple[SlottingSetting, Mapping]], s0: Mapping) -> pd.DataFrame:
    """One row per setting: its fields and identity, `picking_hours`, `moving_hours`, `hours` (their total), the two late counts, their ratios to S0's
    and `passed`. The fields of the measurements and of `s0`: `picking_hours, moving_hours, late_store, late_online`."""
    t = pd.DataFrame([{**dataclasses.asdict(a), "identity": a.identity, **o, "hours": o["picking_hours"] + o["moving_hours"],
                       "ratio_store": _ratio(o["late_store"], s0["late_store"]),
                       "ratio_online": _ratio(o["late_online"], s0["late_online"])} for a, o in measurements])
    return t.assign(passed=(t.late_store <= s0["late_store"]) & (t.late_online <= s0["late_online"]))


def choice(t: pd.DataFrame) -> tuple[int, bool]:
    """Position of the chosen setting in the table, and whether the condition held (module docstring)."""
    passed = t.passed.to_numpy(bool)
    if passed.any():
        return int(np.argmin(np.where(passed, t.hours.to_numpy(float), np.inf))), True
    return int(np.argmin(np.maximum(t.ratio_store.to_numpy(float), t.ratio_online.to_numpy(float)))), False


def at_the_edge(value, grid: Sequence) -> bool:
    """Is the chosen value at an end of the grid: a better one could be outside it. The grid is not widened even so."""
    return value in (grid[0], grid[-1])
