"""K1 Sequence: the tours are Lumoda's; within a tour the slots are visited on the shortest walk.

Which line is on which tour, the queue and `chain` do not change; only `sequence` does. The order within a tour
comes from `walking.shortest`, so no tour can walk further than Lumoda's.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .setting import Setting
from .inputs import ArmInput
from .plan import lumoda_tours, build_plan
from .walking import shortest


def shortest_arrangement(g: ArmInput, arrangement: np.ndarray, new_tour: np.ndarray) -> np.ndarray:
    """The arrangement with the same tours, each in its shortest walking order (`new_tour` stays valid)."""
    tour = np.cumsum(new_tour) - 1
    start = np.flatnonzero(new_tour)
    _, sequence = shortest(tour, g.lines.x.to_numpy()[arrangement], g.lines.y.to_numpy()[arrangement], len(start))
    result = np.empty_like(arrangement)
    result[start[tour] + sequence - 1] = arrangement
    return result


def k1_sequence(g: ArmInput, setting: Setting | None = None) -> pd.DataFrame:
    """K1: K0's tours in shortest walking order. The setting is not used."""
    arrangement, new_tour = lumoda_tours(g)
    return build_plan(g, shortest_arrangement(g, arrangement, new_tour), new_tour)
