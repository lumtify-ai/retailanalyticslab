"""Another slotting: S2, the start-of-season proposal of the Warehouse Slotting case.

The slotting is built from scratch with that case's own functions (`warehouse_slotting`, unchanged); its `output/` is not read. The setting is the one that case
chose for the full cart: a rate-of-sale window of 2 weeks, α 0.2.
"""

from __future__ import annotations

import pandas as pd
from warehouse_slotting import arms, search, slotting
from warehouse_slotting.constants import HISTORY
from warehouse_slotting.runner import read_all

W = 2
ALPHA = 0.2
METHOD = "F"  # full cart


def build(window) -> tuple[pd.DataFrame, dict]:
    """S2's table and its record. The table also holds the day before the window, with Lumoda's slotting (`arms.table`)."""
    estimate = search.estimate(read_all(*HISTORY), HISTORY)
    b = arms.context(read_all(HISTORY[0], window[1]), window, estimate, W, METHOD)
    d = arms.ARMS["S2"].build(b, arms.SlottingSetting(ALPHA))
    slotting.validate(d, b.location)
    return d, {"w": W, "alpha": ALPHA, "method": METHOD, "digest": slotting.digest(d), "estimate": estimate._asdict()}


def extend(lumoda: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    """`d`, with the days before its first day filled by the published slotting: the arms that go to reserve are planned from the start of the data."""
    first = d.valid_from.min()
    before = lumoda.loc[lumoda.valid_from < first, slotting.COLUMNS]
    before = before.assign(valid_to=before.valid_to.clip(upper=first - slotting.ONE_DAY))
    return pd.concat([before, d[slotting.COLUMNS]], ignore_index=True)
