"""Arms: pure functions that build a route plan from an `ArmInput`.

The plan has the form the engine documents (`PLAN_COLUMNS`, the English names of the engine's
`rota.PLAN_SUTUNLARI` through the glossary). An arm does not see the hidden truth, and the plan does not depend
on the path. K0 is Lumoda's plan of today (the published `lumoda_route`); K1 (`sequence`), K2 (`window`),
K3 (`consolidation`), K4 (`vehicle`) and K5 (`local_search`) register in `ARMS`. `sequence` imports this
module's names inside its functions.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import pandas as pd

from . import consolidation, local_search, sequence, vehicle, window
from . import constants as c
from .inputs import ArmInput
from .settings import Settings

PLAN_COLUMNS = ("date", "route_no", "source", "vehicle_type", "departure_min", "sequence", "delivery_id", "share")
PLAN_ORDER = ["date", "route_no", "sequence", "delivery_id"]


@runtime_checkable
class Arm(Protocol):
    name: str
    calibrated: bool

    def grid(self) -> list[Settings]: ...

    def plan(self, g: ArmInput, settings: Settings) -> pd.DataFrame: ...


@dataclass(frozen=True)
class FunctionArm:
    """A record that wraps a plan function and its settings grid as an `Arm`."""
    name: str
    calibrated: bool
    function: Callable[[ArmInput, Settings], pd.DataFrame]
    settings: tuple[Settings, ...] = field(default=(Settings(),))

    def grid(self) -> list[Settings]:
        return list(self.settings)

    def plan(self, g: ArmInput, settings: Settings) -> pd.DataFrame:
        return self.function(g, settings)


def k0_lumoda(g: ArmInput, settings: Settings | None = None) -> pd.DataFrame:
    """K0: Lumoda's published plan, copied in (date, route_no, sequence, delivery_id) order. The settings are
    not used (K0 is not calibrated)."""
    return g.lumoda_route.loc[:, list(PLAN_COLUMNS)].sort_values(
        PLAN_ORDER, kind="stable").reset_index(drop=True).copy()


def grid() -> tuple[Settings, ...]:
    """The grid of the calibrated arms: safety margin × driving margin × savings λ (Ruling R30: the last two
    take one value), in safety-margin order."""
    return tuple(Settings(margin_min=x, driving_margin=dm, savings_lambda=lam)
                 for x, dm, lam in itertools.product(c.GRID_MARGIN_MIN, c.GRID_DRIVING_MARGIN,
                                                     c.GRID_SAVINGS_LAMBDA))


ARMS: dict[str, Arm] = {
    "K0": FunctionArm("K0", calibrated=False, function=k0_lumoda),
    "K1": FunctionArm("K1", calibrated=False, function=sequence.k1_sequence),
    "K2": FunctionArm("K2", calibrated=True, function=window.k2_window, settings=grid()),
    "K3": FunctionArm("K3", calibrated=True, function=consolidation.k3_consolidation, settings=grid()),
    "K4": FunctionArm("K4", calibrated=True, function=vehicle.k4_vehicle, settings=grid()),
    "K5": FunctionArm("K5", calibrated=True, function=local_search.k5_combined, settings=grid()),
}
