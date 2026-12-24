"""The optimality gap: the best batching of small pools, and how far K3 and K5 are from it.

In a pool of at most `POOL_LIMIT` orders, every batch of at most `max_orders` orders that fits the cart is
enumerated; a single order is always allowed. Each batch is a column whose cost is its shortest walk plus sorting
time (K3's objective, `proximity.plan_sec`). A set partitioning model picks the cheapest columns that put every order
in exactly one batch (PuLP with the bundled CBC; serial mode, fixed seed).

`max_orders` is 4: a limit of 20 orders would not bind in a pool this small and the batching question would become
easier. In the comparison K3 and K5 split the same pool under the same limit. The gap is the gap of small pools, not of
tours of 20 orders.
"""

from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import chain, combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pulp

from .setting import Setting
from .inputs import ArmInput
from .batching import order_volume
from .plan import CART_LIMIT
from .constants import PLAN_SPEED_M_SEC
from .proximity import Pool, batch_all, split_pools, plan_sec
from .local_search import improve_all
from .walking import shortest_m

POOL_LIMIT = 10
SAMPLE_ORDERS = (6, 10)  # fewest and most orders of a sample pool
CBC_COMMAND = (pulp.PULP_CBC_CMD.pulp_cbc_path,)
# `-threads 0` is serial mode. 1 and above switch on CBC's multi-threaded mode, which hangs on some of these models,
# never finishes, and does not respect its own time limit either.
CBC_OPTIONS = ("-threads", "0", "-randomSeed", "1", "-randomCbcSeed", "1", "-ratio", "0", "-allow", "0",
               "-timeMode", "elapsed")
KILL_MARGIN_SEC = 15  # if CBC exceeds its time limit by this much, the process is closed (allowance for start-up and writing)


@dataclass(frozen=True, eq=False)
class ExactResult:
    duration_sec: float
    optimal: bool     # the solver proved that nothing better exists
    batch: np.ndarray  # order -> batch no; batches in the order of their smallest orders


def _columns(h: Pool, setting: Setting, max_orders: int) -> tuple[list[tuple[int, ...]], np.ndarray]:
    """The allowed batches (positions in the pool) and their durations (sec)."""
    batch = [k for k in chain.from_iterable(combinations(range(len(h)), n) for n in range(1, max_orders + 1))
             if len(k) == 1 or h.volume[list(k)].sum() <= CART_LIMIT]
    lines = [np.flatnonzero(h.line_order == i) for i in range(len(h))]
    s = [np.concatenate([lines[i] for i in k]) for k in batch]
    size = np.array([len(a) for a in s])
    s = np.concatenate(s)
    metres = shortest_m(np.repeat(np.arange(len(batch)), size), h.x[s], h.y[s], len(batch))
    return batch, metres / PLAN_SPEED_M_SEC + setting.sorting_sec * size * np.array([len(k) > 1 for k in batch])


def _solve_cbc(p: pulp.LpProblem, duration_sec: float) -> None:
    """Solves `p` with CBC and writes the values and status to `p`. PuLP's own call waits for the process without
    limit; here the process is closed at `duration_sec` + `KILL_MARGIN_SEC` and a `TimeoutError` is raised. Temporary
    files are deleted."""

    with tempfile.TemporaryDirectory(prefix="exact_") as folder:
        model, solution = str(Path(folder) / "model.mps"), str(Path(folder) / "solution.txt")
        names = p.writeMPS(model, rename=1)[:3]
        try:
            # on a timeout, `run` closes only the process it started itself and waits for it to end
            r = subprocess.run([*CBC_COMMAND, model, "-sec", str(duration_sec), *CBC_OPTIONS, "-solve",
                                "-printingOptions", "all", "-solution", solution],
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               timeout=duration_sec + KILL_MARGIN_SEC, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired:
            raise TimeoutError(f"CBC did not respect its {duration_sec} sec limit and was closed at {duration_sec + KILL_MARGIN_SEC} sec") from None
        if r.returncode or not Path(solution).exists():
            raise RuntimeError(f"CBC wrote no solution (exit code {r.returncode})")
        state, values_, *_, solution_status = pulp.COIN_CMD(path=CBC_COMMAND[0]).readsol_MPS(solution, p, *names)
    p.assignVarsVals(values_)
    p.assignStatus(state, solution_status)


def exact_batch(pool: Pool, setting: Setting, max_orders: int = 4, duration_sec: float = 60) -> ExactResult:
    """The batching of the pool with the shortest duration. `duration_sec` is the solver's time limit: if it runs out,
    the best solution so far is returned with `optimal=False`; with no solution at all, `RuntimeError`. A solver that does
    not respect the limit is closed (`TimeoutError`)."""
    if not 1 <= len(pool) <= POOL_LIMIT:
        raise ValueError(f"the exact solution is for 1..{POOL_LIMIT} orders: {len(pool)}")
    batches, cost = _columns(pool, setting, max_orders)
    p = pulp.LpProblem("batching", pulp.LpMinimize)
    select = [p.add_variable(f"g{k:04d}", cat=pulp.LpBinary) for k in range(len(batches))]
    p += pulp.lpSum(c * v for c, v in zip(cost.tolist(), select))
    for i in range(len(pool)):
        p += pulp.lpSum(v for k, v in zip(batches, select) if i in k) == 1, f"s{i}"
    _solve_cbc(p, duration_sec)
    if p.sol_status not in (pulp.LpSolutionOptimal, pulp.LpSolutionIntegerFeasible):
        raise RuntimeError(f"CBC found no solution: {pulp.LpSolution[p.sol_status]}")
    first = np.full(len(pool), -1)
    for k, v in zip(batches, select):
        if v.value() > 0.5:
            if (first[list(k)] >= 0).any():
                raise RuntimeError("the exact model's solution put an order in two batches")
            first[list(k)] = k[0]
    if (first < 0).any():
        raise RuntimeError("the exact model's solution leaves an order without a batch")
    batch = np.unique(first, return_inverse=True)[1]
    return ExactResult(plan_sec(pool, batch, setting), p.sol_status == pulp.LpSolutionOptimal, batch)


def samples(g: ArmInput, count_: int, seed: int) -> list[Pool]:
    """`count_` sample pools: a number of online orders within `SAMPLE_ORDERS` released one after another on a random
    workday, i.e. the pool of a short wave. Day, number and first order are equally likely; an order that does not fit a
    cart is skipped, and samples may overlap. A day without enough orders is not drawn."""

    no = np.flatnonzero(g.order.online.to_numpy() & (order_volume(g) <= CART_LIMIT))  # in arrival order
    _, start, size = np.unique(g.order.workday.to_numpy()[no], return_index=True, return_counts=True)
    start, size = start[size >= SAMPLE_ORDERS[1]], size[size >= SAMPLE_ORDERS[1]]
    if not len(start):
        raise ValueError(f"no day has {SAMPLE_ORDERS[1]} orders")
    r = np.random.default_rng(seed)
    pools = []
    for _ in range(count_):
        day, n = r.integers(len(start)), r.integers(SAMPLE_ORDERS[0], SAMPLE_ORDERS[1] + 1)
        a = start[day] + r.integers(size[day] - n + 1)
        pool_no = np.full(len(g.order), -1)
        pool_no[no[a:a + n]] = 0
        pools += split_pools(g, pool_no)
    return pools


@dataclass(frozen=True, eq=False)
class Gap:
    example: pd.DataFrame   # per sample: order_count, exact_sec, optimal and the gap of K3, K5 from the exact solution (%)
    mean: pd.Series    # K3, K5
    worst: pd.Series


def optimality_gap(pools: Sequence[Pool], setting: Setting, max_orders: int = 4, duration_sec: float = 60) -> Gap:
    """By what percentage the duration planned by K3 and by K5 (K3 + `setting.local_rounds` rounds of local search),
    on the same pool and limit, is longer than the exact solution's. In a sample that is not `optimal`, the gap is to the
    best solution so far."""

    if setting.local_rounds < 1:
        raise ValueError("K5's gap needs local_rounds of at least 1")
    exact = [exact_batch(h, setting, max_orders, duration_sec) for h in pools]
    k3 = batch_all(pools, setting, max_orders)
    k5 = improve_all(pools, k3, setting, max_orders)
    d = pd.DataFrame({"order_count": [len(h) for h in pools], "exact_sec": [t.duration_sec for t in exact],
                      "optimal": [t.optimal for t in exact]})
    for name, batches in (("K3", k3), ("K5", k5)):
        d[name] = 100 * (np.array([plan_sec(h, k, setting) for h, k in zip(pools, batches)]) / d.exact_sec - 1)
    return Gap(d, d[["K3", "K5"]].mean(), d[["K3", "K5"]].max())
