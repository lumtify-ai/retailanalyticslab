import time

import pandas as pd

from .. import ordering
from ..core.parameters import Parameters
from .plan import MOVE_COLUMNS, Plan, empty_moves


def solve(candidates: pd.DataFrame, capacity: dict[str, int], p: Parameters) -> Plan:
    """Greedy assignment in score order. It cannot model the route's fixed cost;
    it applies min_route_units with a rough route post-filter (spec §5)."""
    start = time.perf_counter()
    left = dict(capacity)
    given: set[tuple[str, str]] = set()
    chosen: list[dict] = []
    counters = {"positive": 0, "block": 0, "capacity": 0, "selected": 0}

    # Ties in w break by (donor, receiver, option_id) in canonical order.
    ranked = ordering.sort(
        candidates, ["w", "donor", "receiver", "option_id"],
        ascending=[False, True, True, True],
    )
    for row in ranked.itertuples(index=False):
        if row.w <= 0:
            break                                   # all the rest are worse
        counters["positive"] += 1
        if (row.donor, row.option_id) in given:
            counters["block"] += 1
            continue                                # a block goes to one destination
        if left.get(row.receiver, 0) < row.units:
            counters["capacity"] += 1
            continue                                # receiver capacity
        given.add((row.donor, row.option_id))
        left[row.receiver] -= row.units
        counters["selected"] += 1
        chosen.append({k: getattr(row, k) for k in MOVE_COLUMNS})

    df = pd.DataFrame(chosen, columns=MOVE_COLUMNS) if chosen else empty_moves()
    if len(df):
        route_units = df.groupby(["donor", "receiver"]).units.transform("sum")
        df = df[route_units >= p.min_route_units].reset_index(drop=True)
    counters["min_route_cut"] = counters["selected"] - len(df)
    route_count = len(df.groupby(["donor", "receiver"], observed=True)) if len(df) else 0
    return Plan(
        moves=df,
        status="heuristic",           # no claim of proof: no bound either
        seconds=time.perf_counter() - start,
        counters=counters,
        objective=float(df.w.sum()) - route_count * p.route_fixed_cost_try,   # the MIP's objective
    )
