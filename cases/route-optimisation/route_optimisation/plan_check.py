"""Plan check (Review Focus 1): an invalid plan is refused before it is measured.

A plan over capacity or against a rule, measured silently, looks cheap. `check_plan` catches the deterministic
breaches in the plan and raises `InvalidPlan`. The reasons (the keys of `InvalidPlan.reasons`):

- `coverage`: the shares of a delivery of the input do not sum to 1, or the plan has a delivery that is not in
  the input;
- `capacity`: a route's pallet, volume or weight load exceeds its type's capacity;
- `vehicle_type`: a route's type exceeds the smallest `max_vehicle_type` of its stops (or the type is unknown);
- `departure`: a route's departure is empty or before `DC_READY_MIN`;
- `source`: a row leaves from somewhere other than the `DC`;
- `single_type`: more than one vehicle type on a route.

A route's type is the type of its first stop (by sequence); capacity and type are checked with it. The message
carries the reason, the count and the first 5 routes (`date/route_no`; for coverage the delivery_id).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import timing
from .constants import DC, EPS, PART_LOAD
from .engine import DC_READY_MIN
from .inputs import ArmInput

FIRST = 5


class InvalidPlan(ValueError):
    """A plan that must not be measured. `reasons`: reason → explanation."""

    def __init__(self, reasons: dict[str, str]):
        self.reasons = dict(reasons)
        super().__init__("invalid plan: " + "; ".join(f"{k}: {v}" for k, v in self.reasons.items()))


def _routes(keys) -> str:
    a = list(keys)
    return f"{len(a)} routes, first {min(len(a), FIRST)}: " + ", ".join(
        f"{pd.Timestamp(t).date()}/{int(r)}" for t, r in a[:FIRST])


def check_plan(plan: pd.DataFrame, g: ArmInput) -> None:
    """`None` if the plan is valid; otherwise `InvalidPlan` with every reason."""
    b = timing.context(g)
    p = plan.reset_index(drop=True).copy()
    p["date"] = pd.to_datetime(p.date).dt.normalize()
    p["share"] = p["share"].astype(float) if "share" in p else 1.0
    reasons: dict[str, str] = {}

    required = pd.Index(g.delivery.delivery_id)
    total = p.groupby("delivery_id").share.sum()
    total = total.reindex(required.union(total.index), fill_value=0.0)
    bad = total.index[((total - 1).abs() > EPS) | ~total.index.isin(required)]
    if len(bad):
        reasons["coverage"] = (f"{len(bad)} deliveries whose shares do not sum to 1 or that are not in the input, "
                               f"first {min(len(bad), FIRST)}: {list(map(str, bad[:FIRST]))}")

    outside = p[p.source != DC]
    if len(outside):
        reasons["source"] = f"rows leaving from somewhere other than the {DC}; " + _routes(
            outside.drop_duplicates(["date", "route_no"])[["date", "route_no"]].itertuples(index=False))

    r = p[p.vehicle_type != PART_LOAD].sort_values(["date", "route_no", "sequence"], kind="stable")
    if len(r):
        dlv = [b.delivery.get(t) for t in r.delivery_id]
        r = r.assign(
            pallets=r.share * [x.pallets if x else 0.0 for x in dlv],
            volume=r.share * [x.volume_dm3 if x else 0.0 for x in dlv],
            weight=r.share * [x.weight_kg if x else 0.0 for x in dlv],
            upper=[b.max_type[x.node] if x else np.inf for x in dlv])  # coverage catches the unknown
        gr = r.groupby(["date", "route_no"], sort=True)
        route = gr.agg(vtype=("vehicle_type", "first"), type_count=("vehicle_type", "nunique"),
                       pallets=("pallets", "sum"), volume=("volume", "sum"),
                       weight=("weight", "sum"), upper=("upper", "min"))
        route["departure"] = gr.departure_min.nth(0).to_numpy()  # the first stop's departure

        many = route.index[route.type_count > 1]
        if len(many):
            reasons["single_type"] = "more than one vehicle type; " + _routes(many)

        a = [b.vehicle.get(t) for t in route.vtype]
        undefined = np.array([x is None for x in a])
        cap = np.array([x.capacity if x else [np.inf] * 3 for x in a])
        over = ((route[["pallets", "volume", "weight"]].to_numpy() > cap + EPS).any(axis=1))
        if over.any():
            reasons["capacity"] = "pallets, volume or weight over capacity; " + _routes(route.index[over])

        rank = np.array([x.rank if x else -1 for x in a])
        large = undefined | (rank > route.upper.to_numpy())
        if large.any():
            reasons["vehicle_type"] = ("the type exceeds the smallest max_vehicle_type of the stops; "
                                       + _routes(route.index[large]))

        early = route.departure.isna() | (route.departure < DC_READY_MIN - EPS)
        if early.any():
            reasons["departure"] = (f"departure empty or before the DC is ready ({DC_READY_MIN} min); "
                                    + _routes(route.index[early]))

    if reasons:
        raise InvalidPlan(reasons)
