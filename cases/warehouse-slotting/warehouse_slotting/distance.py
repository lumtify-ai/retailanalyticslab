"""Walking distance in the warehouse (metres): from the dispatch area to a slot and back, and between two slots.

The dimensions are the layer's published constants (`engine`) and the metric is that of the measurement engine. Aisles run in the y
direction, with a cross-aisle at both ends (y = 0 and y = aisle length). Within an aisle the walk is |Δy|; to another aisle it
goes by the front or the back cross-aisle, whichever is shorter. The dispatch area is in front of the front cross-aisle.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import AISLE_LENGTH_M, DISPATCH_POINT

SAME_AISLE_M = 1e-9  # with a smaller difference in x it is the same aisle


def between_m(x1, y1, x2, y2) -> np.ndarray:
    """One-way walk from slot (x1, y1) to slot (x2, y2); the arrays are broadcast."""
    x1, y1, x2, y2 = map(np.asarray, (x1, y1, x2, y2))
    dx, y = np.abs(x1 - x2), y1 + y2
    return np.where(dx < SAME_AISLE_M, np.abs(y1 - y2), dx + np.minimum(y, 2 * AISLE_LENGTH_M - y))


def round_trip_m(location: pd.DataFrame) -> np.ndarray:
    """From the dispatch point to every slot and back, in the row order of `location`."""
    sx, sy = DISPATCH_POINT
    y = location.y.to_numpy()
    spur = np.minimum(*(np.abs(y - cross) + abs(sy - cross) for cross in (0.0, AISLE_LENGTH_M)))
    return 2 * (np.abs(location.x.to_numpy() - sx) + spur)
