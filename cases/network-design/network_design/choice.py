"""The rules of choice, the tie, the price of a day and the break-evens. Takes only numbers, returns numbers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from . import constants as c
from .arms import CANDIDATES

SHARE_REASON = f"the difference is less than {c.TIE_SHARE * 100:g}% of Gebze alone"
SIGN_REASON = "not the same sign on every path"
BY_GOODS = ("annual_last_leg_try", "annual_linehaul_try", "annual_handling_try")
EPS = 1e-9


def _complete(table: Mapping, expected: Sequence, name: str) -> None:
    if set(table) != set(expected):
        raise ValueError(f"{name} must be {sorted(expected)}, given {sorted(table)}")


def choose_limit(table: Mapping[int, float]) -> int:
    """A1's limit. `table`: km -> annual TRY. The largest limit within `LIMIT_SHARE` of the cheapest: the truck is not given up
    without need."""
    _complete(table, c.LIMIT_GRID, "the grid")
    threshold = min(table.values()) * (1 + c.LIMIT_SHARE) + EPS
    return max(km for km, tl in table.items() if tl <= threshold)


def choose_network(table: Mapping[str, float]) -> str:
    """The headline network, with its assignment. `table`: candidate -> net annual TRY. On a tie the first in `CANDIDATES`."""
    _complete(table, CANDIDATES, "the candidates")
    return min(CANDIDATES, key=lambda name: round(table[name], 6))


def monday_limit(table: Mapping[int, float]) -> int:
    """The limit of a route method: the cheapest, on a tie the larger. In the method's favour, each competes at its own best."""
    _complete(table, c.MONDAY_GRID, "the grid")
    return min(table, key=lambda km: (round(table[km], 6), -km))


def late_stores(a0: pd.DataFrame, a2: pd.DataFrame) -> list[str]:
    """The stores with more than `LATE_SHARE` of their deliveries on a truck in A0 and by part load in A2 (`Measurement.stores`,
    CAL)."""
    before, after = (x.set_index("store_id").part_load_share.astype(float) for x in (a0, a2))
    return sorted(before.index[(after - before) > c.LATE_SHARE])


def scaled_cost(summaries: Sequence[Mapping], dispatch_ratio: Sequence[float]) -> tuple[list[float], bool]:
    """The annual cost path by path, and whether it was scaled. Transport is measured with the published deliveries; if the arm's
    simulation shipped a number of units more than `DISPATCH_THRESHOLD` from today's in the median, the items that depend on the
    goods are multiplied by the ratio of units."""
    scale = abs(float(np.median(dispatch_ratio)) - 1) > c.DISPATCH_THRESHOLD
    return [z["annual_cost_try"] + (scale and (r - 1) * sum(z[k] for k in BY_GOODS))
            for z, r in zip(summaries, dispatch_ratio, strict=True)], scale


def tie(a: Sequence[float], b: Sequence[float], base: float) -> tuple[bool, list[str]]:
    """The net costs of two networks paired path by path; `base` is A2's annual cost. (is it a tie, the reasons)."""
    gap = np.array([x - y for x, y in zip(a, b, strict=True)])
    reasons = [SHARE_REASON] * bool(abs(np.median(gap)) < c.TIE_SHARE * base - EPS)
    reasons += [SIGN_REASON] * (not ((gap > EPS).all() or (gap < -EPS).all()))
    return bool(reasons), reasons


def day_price(cost_gap: float, gross_profit_gap: float, days: float) -> dict | None:
    """The annual price of one mean day gained and the gross profit it brings. `days`: the mean replenishment days the arm gains,
    from the target day. `None` for an arm that gains less than `DAY_THRESHOLD`: there is no day to divide by."""
    if days < c.DAY_THRESHOLD:
        return None
    return {"days": days, "price": cost_gap / days, "return": gross_profit_gap / days}


def break_even(saving: float, new_part_load_try: float, truck_before: float, truck_after: float) -> dict[str, float | None]:
    """Where the saving without a facility (annual TRY) ends, the plan unchanged:

    - `tariff_factor`: if only the tariff of the goods newly moved to part load is multiplied by this;
    - `freed_share`: if this share of the freed truck cost (before − after) cannot be cut and goes on being paid;
    - `truck_share`: if this share of today's truck cost is paid whether the trucks work or stand still.
    """
    freed = truck_before - truck_after
    return {"tariff_factor": 1 + saving / new_part_load_try if new_part_load_try > 0 else None,
            "freed_share": saving / freed if freed > 0 else None,
            "truck_share": (saving + truck_after) / truck_before if truck_before > 0 else None}


def facility_at_most(cost: float, net_gap: float) -> float:
    """The most the facility's fixed cost and opening share (`cost`, annual) could be for the network's net to come down to A2's.
    Below zero the facility is dear even for free. `net_gap`: the network's net − A2's net."""
    return cost - net_gap
