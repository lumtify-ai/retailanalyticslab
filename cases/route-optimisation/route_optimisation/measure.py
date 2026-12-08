"""Measurement: the layer's route measurement, with the late count and the late condition on top (Global
Constraints, spec §4.2).

The late count is the size of the union of two sets:
- routed deliveries with a `window_breach` or a `day_slip` (a delivery is late if any share of it is);
- deliveries Lumoda routes (`lumoda_measurement.stops`) but of which the arm pushed any share to part load. Part
  load has no time model: if the pushed delivery were not counted, the on-time share would rise by shrinking
  its denominator (Review Focus 3).
Routing what Lumoda sends by part load is free; if that delivery is late it enters the first set.

Condition: the arm passes if on every path its late count does not exceed Lumoda's on the same path.

The engine is reached through `engine` (`measure_routes`, `on_paths`); the measurements are English
(`engine.RouteMeasurement`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from . import engine
from .constants import PATHS
from .engine import RouteMeasurement


def late_sets(m: RouteMeasurement, lumoda_measurement: RouteMeasurement) -> tuple[set, set]:
    """Routed late deliveries (window breach or day slip) and those pushed from Lumoda's routed set to part
    load."""
    d = m.stops
    late = set(d.delivery_id[d.window_breach | d.day_slip])
    pushed = set(lumoda_measurement.stops.delivery_id) & set(m.part_load.delivery_id)
    return late, pushed


def late_count(m: RouteMeasurement, lumoda_measurement: RouteMeasurement) -> int:
    """Routed late deliveries ∪ those pushed from Lumoda's routed set to part load; the union counts once."""
    late, pushed = late_sets(m, lumoda_measurement)
    return len(late | pushed)


def measure_late(plan: pd.DataFrame, data, path: int, lumoda_measurement: RouteMeasurement) -> RouteMeasurement:
    """`engine.measure_routes`, with `late` (the union), `late_routed` and `pushed` in `summary`.
    `lumoda_measurement` is Lumoda's (K0) measurement on the same path, on the same days."""
    m = engine.measure_routes(plan, data, path)
    late, pushed = late_sets(m, lumoda_measurement)
    m.summary.update(late=len(late | pushed), late_routed=len(late), pushed=len(pushed))
    return m


def on_paths(plan: pd.DataFrame, data, lumoda_measurements: Mapping[int, RouteMeasurement],
             paths: Sequence[int] = PATHS) -> pd.DataFrame:
    """The plan measured with `measure_late` on every path, each with that path's Lumoda measurement. One
    summary per path (index `path`). A path without a Lumoda measurement: `ValueError`."""
    missing = [y for y in paths if y not in lumoda_measurements]
    if missing:
        raise ValueError(f"path without a Lumoda measurement: {missing}")
    return engine.on_paths(lambda p, v, y: measure_late(p, v, y, lumoda_measurements[y]), plan, data, paths)


@dataclass(frozen=True)
class Condition:
    paths_held: int         # paths whose late count does not exceed Lumoda's
    passed: bool            # held on every path
    excess: dict[int, int]  # path not held -> by how many lates it exceeds Lumoda


def condition(arm: pd.DataFrame, lumoda: pd.DataFrame) -> Condition:
    """`arm` and `lumoda` are `on_paths` outputs (index `path`, column `late`). The path sets must be equal."""
    if len(arm) == 0 or set(arm.index) != set(lumoda.index):
        raise ValueError(f"paths differ or empty: arm {sorted(arm.index)}, Lumoda {sorted(lumoda.index)}")
    diff = arm.late - lumoda.late.reindex(arm.index)
    excess = {int(y): int(f) for y, f in diff.sort_index().items() if f > 0}
    return Condition(paths_held=int(len(diff) - len(excess)), passed=not excess, excess=excess)
