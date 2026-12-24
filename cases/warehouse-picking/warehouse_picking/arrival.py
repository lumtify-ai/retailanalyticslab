"""The decomposition arm: K5's waves, schedule and queue priority; within a wave, proximity is ignored.

The orders of a wave go onto carts in arrival order. A cart closes when it holds `setting.max_orders` orders or the
next order does not fit, and that order opens the new cart. Proximity is never used: the gap between K5 and this arm
is the share of proximity and local search, and the gap to Lumoda is the share of the full cart, the shortest walk
within a tour and the cutoff schedule.

Its setting was not chosen (it is K5's) and it is not a headline candidate. The module was written after the long run
and is not part of the arm keys.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .setting import Setting
from .inputs import ArmInput
from .cutoff import k4_cutoff
from .arms import FunctionArm
from .plan import CART_LIMIT
from .proximity import Batcher, Pool


def arrival_batches(pools: Sequence[Pool], setting: Setting) -> list[np.ndarray]:
    """Per pool, order -> cart. `order_no` is arrival order (`inputs`)."""
    result = []
    for h in pools:
        batch = np.empty(len(h), np.int64)
        cart, count_, full = 0, 0, 0.0
        for i in np.argsort(h.order_no, kind="stable").tolist():
            v = float(h.volume[i])
            if count_ and (count_ == setting.max_orders or full + v > CART_LIMIT):
                cart, count_, full = cart + 1, 0, 0.0
            batch[i] = cart
            count_, full = count_ + 1, full + v
        result.append(batch)
    return result


def _plan(g: ArmInput, setting: Setting, batcher: Batcher | None = None) -> pd.DataFrame:
    return k4_cutoff(g, setting, batcher or arrival_batches)


FULL_CART = FunctionArm("full_cart", _plan)
