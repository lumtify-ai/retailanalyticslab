"""The arms: which return goes into which carton (`plan`) and how the cartons go to the shelf (`trips`).

An arm is six decisions: the carton type; sorting at the desk (none, zones of equal numbers of aisles, zones by density, the whole batch laid out in slot
order); when an open carton is closed (end of the day or of the batch); whether the carton goes through reserve; whether it goes on a cart or one at a time;
whether the cartons on the cart are emptied together (`open`: every one of them is searched at every slot) or one by one. The first five of `ARMS` are the
ladder, the others are controls.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
from typing import NamedTuple

import numpy as np
import pandas as pd

from . import zoning
from .constants import EPS
from .engine import CART_VOLUME_DM3
from .filling import fill, group_code
from .inputs import Inputs, return_rank
from .walking import Distance, Slot, s_order


@dataclass(frozen=True)
class Arm:
    name: str
    carton: str = "Medium"
    sorting: str = "none"  # none, aisle, density, in_order
    closing: str = "batch"  # day, batch
    reserve: bool = False
    cart: bool = True
    open: bool = False

    @property
    def zoned(self) -> bool:
        """Does it sort into K open cartons at the desk?"""
        return self.sorting in ("aisle", "density")


ARMS = {k.name: k for k in (
    Arm("R0", closing="day", reserve=True, cart=False),
    Arm("R1", closing="day", reserve=True),
    Arm("R2"),
    Arm("R3", open=True),
    Arm("R4", sorting="aisle"),
    Arm("R2_day", closing="day"),
    Arm("R4_day", sorting="aisle", closing="day"),
    Arm("R2_no_cart", cart=False),
    Arm("R4_no_cart", sorting="aisle", cart=False),
    Arm("R0_large", carton="Large", closing="day", reserve=True, cart=False),
    Arm("R1_large", carton="Large", closing="day", reserve=True),
    Arm("R2_large", carton="Large"),
    Arm("R3_large", carton="Large", open=True),
    Arm("R4_large", carton="Large", sorting="aisle"),
    Arm("R0_extra_large", carton="Extra Large", closing="day", reserve=True, cart=False),
    Arm("both", sorting="aisle", open=True),
    Arm("density", sorting="density"),
    Arm("in_order", sorting="in_order"),
)}


class Carton(NamedTuple):
    """A carton put on the cart. `no` is its `carton_no` within the day, `batch` the batch it was closed in, `target` its reserve slot (only meaningful for an arm
    with reserve), `slots` the slots of its products (one per plan row, with repeats)."""
    no: int
    zone: int
    batch: int
    units: int
    target: Slot
    slots: tuple[Slot, ...]


class Trip(NamedTuple):
    """One trip; `cartons` are in the order of emptying. `batch` is the one the cart can leave in: the one its last carton was closed in."""
    day: pd.Timestamp
    batch: int
    cartons: tuple[Carton, ...]


def _zones(arm: Arm, g: Inputs, K: int) -> np.ndarray:
    if arm.sorting == "density":
        return zoning.by_density(g.returns, g.occupied_aisles, K)
    return np.concatenate([zoning.by_aisle(x, g.occupied_aisles(day), K) for day, x in g.returns.groupby("date")])


def _slot_order(g: Inputs) -> np.ndarray:
    """The row numbers of `g.returns`, each batch within itself in the S order of the slots; the order of arrival within a slot."""
    d, distance = g.returns, Distance(g.location)
    place = np.empty(len(d), np.int64)
    for i in d.groupby(["date", "batch"]).indices.values():
        slots = d.slot.to_numpy(object)[i]
        sequence = {z.location_id: k for k, z in enumerate(s_order(map(distance.slot, slots)))}
        place[i] = [sequence[z] for z in slots]
    return np.lexsort((place, d.batch, d.date))  # stable: the row order where equal


def plan(arm: Arm, g: Inputs, K: int | None = None) -> pd.DataFrame:
    """The arm's carton plan for every day in `g` (the table of `fill`). `K` is used only by the arms that sort into zones at the desk; the number of zones opened
    depends on the occupied aisles and can be less than K.

    For an arm that goes to reserve `g` must start on the first day of the data (the reserve cursor runs on through the days), for the density arm it must hold the
    28 days before the first measured day; `measure.measure` checks both."""
    n = len(g.returns)
    zone = np.zeros(n, np.int64)
    if arm.zoned:
        if K is None or K < 1:
            raise ValueError(f"{arm.name} needs the number of zones K: {K}")
        zone = _zones(arm, g, K)
    sequence = _slot_order(g) if arm.sorting == "in_order" else np.arange(n)
    group = zone if arm.closing == "day" else group_code(g.returns.batch, zone)
    return fill(g.returns, sequence, group, arm.carton, g)


def cart_capacity(carton_type: str, g: Inputs) -> int:
    """The number of cartons that go on the cart, by the outer volume of the carton."""
    return int((CART_VOLUME_DM3 + EPS) // float(g.carton_type.set_index("carton_type").volume_dm3[carton_type]))


def trips(arm: Arm, plan: pd.DataFrame, g: Inputs) -> list[Trip]:
    """The trips of the cartons, in day order. The cart is filled by zone, then by order of closing; it does not go beyond the day when cartons are closed by `day`, nor
    beyond the batch when by `batch`, and the last one leaves even if it is not full. In an arm without a cart every carton is a separate trip. A batch without
    returns has no trip."""
    distance = Distance(g.location)
    row = pd.Index(g.returns.return_id).get_indexer(plan.return_id)
    if (row < 0).any():
        raise ValueError("the plan has a return_id that is not in the inputs")
    # a group has a single open carton at a time: the `carton_no` (opening) order is the order of closing within a zone
    p = (plan.assign(slot=g.returns.slot.to_numpy(object)[row], scope=plan.batch if arm.closing == "batch" else 0, rank=return_rank(plan.return_id))
         .sort_values(["date", "scope", "sort_zone", "carton_no", "rank"], kind="stable"))
    start = np.flatnonzero(~p.duplicated(["date", "carton_no"]).to_numpy())
    slots = [distance.slot(z) for z in p.slot]
    b = p.iloc[start]
    cartons = [((day, scope), Carton(no, zone, batch, units, distance.slot(target), tuple(slots[i:j])))
               for day, scope, no, zone, batch, units, target, i, j in zip(
                   b.date, b.scope.tolist(), b.carton_no.tolist(), b.sort_zone.tolist(), b.batch.tolist(),
                   np.add.reduceat(p.units.to_numpy(), start).tolist(), b.target_location_id, start, [*start[1:], len(p)])]
    capacity = cart_capacity(arm.carton, g) if arm.cart else 1
    result = []
    for (day, _), x in groupby(cartons, key=lambda z: z[0]):
        x = [k for _, k in x]
        for i in range(0, len(x), capacity):
            load = tuple(x[i:i + capacity])
            result.append(Trip(day, max(k.batch for k in load), load))
    return result
