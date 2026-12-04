import os
import re
import tempfile
import time

import pandas as pd
import pulp

from .. import ordering
from ..core.parameters import Parameters
from .plan import MOVE_COLUMNS, Plan, empty_moves


def build(
    candidates: pd.DataFrame, capacity: dict[str, int], p: Parameters
) -> tuple[pulp.LpProblem, dict, dict]:
    """Builds the spec §6 formulation; does not solve it.

    It stands apart because `report.py` reads the variable and constraint counts and
    the LP gap from this model. If the formulation were written in two places, the
    article's number and the solved model would silently drift apart.

    Order matters: CBC's search follows the column and row order of the model it is
    given, and a plan that stops at the node limit depends on it. PuLP writes the
    columns sorted by variable name (`x_<row>`, then `y_<donor>_<receiver>`; store ids
    are fixed width, so the names sort in canonical store order) and the rows in the
    order the constraints are added; the groups below are taken in canonical order
    (`ordering.groups`), the order of the Turkish edition, so the model CBC receives
    is the Turkish edition's model.
    """
    model = pulp.LpProblem("block_transfer", pulp.LpMaximize)
    x = {i: pulp.LpVariable(f"x_{i}", cat="Binary") for i in candidates.index}
    routes = sorted(set(zip(candidates.donor, candidates.receiver)),
                    key=lambda r: ordering.row_key(["donor", "receiver"], r))
    y = {r: pulp.LpVariable(f"y_{r[0]}_{r[1]}", cat="Binary") for r in routes}

    model += (
        pulp.lpSum(candidates.loc[i, "w"] * x[i] for i in candidates.index)
        - p.route_fixed_cost_try * pulp.lpSum(y.values())
    )

    for (donor, option), group in ordering.groups(candidates, ["donor", "option_id"]):
        model += pulp.lpSum(x[i] for i in group.index) <= 1          # a block goes to one destination

    # One capacity row per receiver category, observed or not: the Turkish edition
    # groups by its categorical receiver column with pandas' default (`observed=False`),
    # which yields every category, so a store that receives nothing gets an empty row
    # (`candidates.store_categories`). The model must keep those rows to be the same model.
    for receiver in _receiver_domain(candidates):
        rows = candidates.index[candidates.receiver.astype(object) == receiver]
        model += (
            pulp.lpSum(int(candidates.loc[i, "units"]) * x[i] for i in rows)
            <= capacity.get(receiver, 0)
        )

    for r, group in ordering.groups(candidates, ["donor", "receiver"]):
        for i in group.index:
            model += x[i] <= y[r]                                    # no move without an open route
        model += (
            pulp.lpSum(int(candidates.loc[i, "units"]) * x[i] for i in group.index)
            >= p.min_route_units * y[r]                              # an open route fills a shipment
        )

    return model, x, y


def _receiver_domain(candidates: pd.DataFrame) -> list:
    """The receivers that get a capacity row, in canonical order: every category of a
    categorical `receiver` column, otherwise the receivers present."""
    column = candidates.receiver
    if isinstance(column.dtype, pd.CategoricalDtype):
        return ordering.sorted_ids("receiver", column.cat.categories)
    return ordering.sorted_ids("receiver", column)


# PuLP's `solve()` return (LpStatus) is LpStatusOptimal also for a CBC run that stopped
# at the time or node limit with a feasible solution: "optimal" does not mean proof.
# The proof is carried by the solution status (`sol_status`).
STATUSES = {
    pulp.LpSolutionOptimal: "optimal",          # within the gap tolerance (see solve)
    pulp.LpSolutionIntegerFeasible: "limit",    # stopped at a safety limit, best feasible solution
}


def last_bound(log: str) -> float | None:
    """CBC 2.10.3's last upper bound from its log (a maximisation model, TRY).

    In the result block CBC writes an `Upper bound:` line when a gap remains
    (stopped within tolerance, node or time limit). At a proven optimum it does not:
    the bound is then the objective itself ("Optimal solution found" + `Objective
    value:`). None if neither is there."""
    upper = re.search(r"^Upper bound:\s+(\S+)", log, re.MULTILINE)
    if upper:
        return float(upper.group(1))
    if re.search(r"^Result - Optimal solution found\s*$", log, re.MULTILINE):
        objective = re.search(r"^Objective value:\s+(\S+)", log, re.MULTILINE)
        if objective:
            return float(objective.group(1))
    return None


def solve(candidates: pd.DataFrame, capacity: dict[str, int], p: Parameters) -> Plan:
    """The spec §6 formulation: x the block decision, y the route opening.

    Stops on the relative gap (`gapRel = p.mip_gap_rel`): CBC stops when the
    difference between its solution's objective and the remaining tree's upper bound
    falls under this ratio. The statuses mean:

        "optimal"  CBC stopped within the gap tolerance. NOT a proven optimum; what
                   is proven is that the solution is at most `mip_gap_rel` from the
                   optimum ("at most x% from the optimum").
        "limit"    one of the safety limits (node or time) stopped it before the
                   gap closed; the best feasible solution, no gap guarantee.
        "error"    no integer solution; the plan is empty.

    Serial search: the same input gives the same plan. The node limit and the time
    limit are safety nets only; the node limit binds before the time limit so that a
    cell that hits the safety net also gives the same plan whatever the machine's
    speed.

    `threads=0` on purpose: in CBC 0 means serial branch and bound; `threads=1`
    opens the parallel code path with one worker. In the CBC 2.10.3 that PuLP ships,
    that path hangs on some runs and crashes on others with the same input
    (measurement: task 5 report). `None` is serial too, but 0 states the intent.

    The last upper bound (`Plan.bound`) is read from CBC's log: the log is written to
    a temporary file, read and deleted. The summary computes "at most x% from the
    optimum" (`gap_pct`) from it.
    """
    # No warm start (the greedy plan) on purpose: CBC 2.10.3 on Windows breaks the
    # `-mips` path and records the starting objective with the wrong sign under
    # `-max`; once fixed, it made the node-limited cells worse (task 5 report).
    start = time.perf_counter()
    if len(candidates) == 0:
        return Plan(empty_moves(), "optimal", time.perf_counter() - start, objective=0.0)

    model, x, y = build(candidates, capacity, p)
    handle, log_path = tempfile.mkstemp(prefix="block_transfer_cbc_", suffix=".log")
    os.close(handle)
    try:
        model.solve(pulp.PULP_CBC_CMD(
            msg=0,
            threads=0,
            gapRel=p.mip_gap_rel,
            timeLimit=p.mip_time_limit_s,
            maxNodes=p.mip_node_limit,
            logPath=log_path,
        ))
        with open(log_path, encoding="utf-8", errors="replace") as f:
            bound = last_bound(f.read())
    finally:
        os.remove(log_path)
    status = STATUSES.get(model.sol_status, "error")
    if status == "error":
        # no integer solution: variable values (if any) come from the LP relaxation, not a plan
        return Plan(empty_moves(), status, time.perf_counter() - start, objective=None)

    chosen = candidates.loc[[i for i in candidates.index if x[i].value() and x[i].value() > 0.5]]
    df = chosen[MOVE_COLUMNS].reset_index(drop=True) if len(chosen) else empty_moves()
    objective = float(pulp.value(model.objective))
    return Plan(df, status, time.perf_counter() - start, objective=objective, bound=bound)
