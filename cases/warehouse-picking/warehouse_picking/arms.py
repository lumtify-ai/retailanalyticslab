"""The arms: a registry of pure functions that build a picking plan from `ArmInput`.

An arm does not see the hidden truth, and its plan does not depend on the path. The form of a plan and its building
blocks are in `plan.py`.

K0 is Lumoda's current rule, the engine's own rule written out in the case: order by order, S-shape walking, a new
tour when the cart is full, a queue in arrival order. Each of the other arms is in its own module and is registered
in `ARMS` here.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import product
from typing import Protocol, runtime_checkable

import pandas as pd

from .setting import Setting
from .inputs import ArmInput
from .batching import k2_batching
from .cutoff import k4_cutoff
from .plan import lumoda_tours, build_plan
from .constants import (
    EVENING_GRID,
    WAVE_GRID_K3,
    WAVE_GRID_K4,
    DEFER_GRID,
    N_GRID,
    LAST_GRID,
    LOCAL_ROUNDS,
)
from .sequence import k1_sequence
from .proximity import Batcher, k3_proximity
from .local_search import k5_combined


@runtime_checkable
class Arm(Protocol):
    name: str

    def grid(self) -> list[Setting]: ...

    def plan(self, g: ArmInput, setting: Setting, batcher: Batcher | None = None) -> pd.DataFrame: ...


@dataclass(frozen=True)
class FunctionArm:
    """A registry entry that wraps a plan function and its grid of settings as an `Arm`."""
    name: str
    function: Callable[..., pd.DataFrame]
    settings: tuple[Setting, ...] = field(default=(Setting(),))

    def grid(self) -> list[Setting]:
        return list(self.settings)

    def plan(self, g: ArmInput, setting: Setting, batcher: Batcher | None = None) -> pd.DataFrame:
        """`batcher` only in K3–K5: it replaces the function that splits the waves (the runner's cache)."""
        return self.function(g, setting) if batcher is None else self.function(g, setting, batcher)


def k0_lumoda(g: ArmInput, setting: Setting | None = None) -> pd.DataFrame:
    """K0: Lumoda's current plan. Orders in arrival order (`order_no`), each order on its own tours and with a
    single picker. The setting is not used."""

    return build_plan(g, *lumoda_tours(g))


ARMS: dict[str, Arm] = {
    "K0": FunctionArm("K0", k0_lumoda),
    "K1": FunctionArm("K1", k1_sequence),
    "K2": FunctionArm("K2", k2_batching, tuple(Setting(n=n) for n in N_GRID)),
    "K3": FunctionArm("K3", k3_proximity, tuple(Setting(wave_min=d) for d in WAVE_GRID_K3)),
    "K4": FunctionArm("K4", k4_cutoff, tuple(
        Setting(wave_min=d, last_min=last, evening_wave_min=a, defer_evening=e)
        for d, last, a, e in product(WAVE_GRID_K4, LAST_GRID, EVENING_GRID, DEFER_GRID))),
    "K5": FunctionArm("K5", k5_combined, (Setting(local_rounds=LOCAL_ROUNDS),)),
}
