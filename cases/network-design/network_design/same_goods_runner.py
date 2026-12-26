"""The runner of the same-goods measurement (`same_goods`); runs after `collect`, does not change `run.json` or its keys.

    cd cases/network-design
    ..\\..\\.venv\\Scripts\\python -m network_design.same_goods_runner --trial   # two months, path 0: five minutes
    ..\\..\\.venv\\Scripts\\python -m network_design.same_goods_runner           # 81 runs, close to four hours

On every path A0 first runs with the engine itself and its continuous orders are stored; then the two assignments of Ankara and Adana, "every
store in 1 day" and "late stores" run with those orders. On path 0 A0 also runs with its own orders: all its tables must be the same as the
engine's. Last "every store in 1 day" runs with the engine's own rule: the gap between the two measurements is split by product group. A5's
days are A4's, A2's are A0's; they share their runs.

Everything that will run is built and tried before the measurement. There is one file per job (`output/same_goods/<key>/`), a run that was
killed goes on with the same command; the jobs run in order on a single worker, since the later ones read A0's file. The result is in
`output/same_goods.json`: the gaps to A0, annual, path by path (`aggregate.sales_table`), all products and continuous and seasonal apart;
the nets and ties of the networks against A2 with the headline's functions and the same measured transport cost (`aggregate.compare`,
`choice.tie`). The days of A1 and A3 are A0's, their sales gaps are zero, they are not here.

This file is NOT CHANGED while a run is going on: the check "the code changed" does not cover it, and the key of the result is worked out
from the disk at the very end. The slices of the gaps per option (`aggregate.years`) are inside the run records but not in their keys: if
the slices change, `output/same_goods/` is deleted. The path of the records, their signature and the option totals are checked by the
CONSERVATION section of `report.py`.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import aggregate, infrastructure, jobs, runner, same_goods
from . import constants as c
from .infrastructure import code_digest, digest, read_json, write_json
from .sales_job import Vector

REPLAYED = ("A4_fast", "A4_cheap", "A6_fast", "A6_cheap", "one_day", "late_stores")
SAME_DAYS = {"A2": "A0", "A5_fast": "A4_fast", "A5_cheap": "A4_cheap"}  # an arm with the same days -> its run
NETWORKS = ("A2", "A4_fast", "A4_cheap", "A5_fast", "A5_cheap", "A6_fast", "A6_cheap")
OWN, ENGINE = "A0_own", "one_day_engine"
GROUPS = {"total": None, "continuous": same_goods.GROUPS[0], "seasonal": same_goods.GROUPS[1]}


@dataclass(frozen=True)
class Scope:
    """`window`: the days sales are measured on; `cost`: the window of the transport cost (`runner.WINDOWS`)."""

    cost: str
    window: tuple[str, str]
    paths: tuple[int, ...]
    folder: Path


FULL = Scope("headline", c.HEADLINE, c.PATHS, runner.OUTPUT)
# Two months of the calibration year only: tries the run, its result says nothing
TRIAL = Scope("cal", (c.CAL[0], "2023-02-26"), (0,), runner.OUTPUT / "same_goods_trial")


def key(k: runner.Runner) -> str:
    """The key of the runs: the sales code and `same_goods`. This module is only in the key of the result."""
    return digest(k.keys["sales"], code_digest("network_design", ["same_goods"]))


def result_key(k: runner.Runner) -> str:
    return digest(key(k), k.keys["run"], code_digest("network_design", ["same_goods_runner"]))


def vectors(k: runner.Runner) -> dict[str, Vector]:
    """The days to run, the headline's; a day that cannot be run, or a shared arm whose days have drifted apart, fails here."""
    chosen = k.calibration()["chosen"]
    v = {name: x for name, (x, _) in runner.sales_requests(runner.day_vectors(k, chosen), chosen["late_stores"]).items()}
    if different := [name for name, original in SAME_DAYS.items() if v[name] != v[original]]:
        raise RuntimeError(f"arms whose days must be the same have drifted apart: {different}")
    return {name: v[name] for name in ("A0", *REPLAYED)} | {OWN: v["A0"], ENGINE: v["one_day"]}


def jobs_of(k: runner.Runner, scope: Scope) -> dict[tuple[str, int], dict]:
    """(run, path) -> the inputs of `same_goods.job`, in the order they will run. The engine's runs are compared with the stored sales record
    of the headline; a run without a record in the headline is a `FileNotFoundError`."""
    v, last = vectors(k), scope.window[1]
    folder = scope.folder / "same_goods" / key(k) / last

    def job(name: str, path: int, **extra) -> tuple[tuple[str, int], dict]:
        return (name, path), dict(v=v[name], last_day=last, path=path, slices=aggregate.years(scope.window),
                                  target=folder / f"{name}_{v[name].identity}_p{path}.json", **extra)

    def recorded(name: str, path: int) -> Path | None:
        y = k._sales_path(scope.cost, v[name], path)
        if not y.exists() and scope.cost == "headline":
            raise FileNotFoundError(f"{y} is not there: first the block `headline`")
        return y if y.exists() else None

    out = []
    for path in scope.paths:
        a0 = job("A0", path, recorded=recorded("A0", path))
        out += [a0, *([job(OWN, path, a0=a0[1]["target"], equal=True)] if path == 0 else []),
                *(job(name, path, a0=a0[1]["target"]) for name in REPLAYED)]
    return dict(out + [job(ENGINE, path, recorded=recorded(ENGINE, path)) for path in scope.paths])


def _start(function: Callable, arguments: Mapping) -> None:
    function(**arguments)


def measure(k: runner.Runner, scope: Scope, log: Callable[[str], None], function: Callable = same_goods.job, workers: int = 1) -> dict[tuple[str, int], dict]:
    """Does the missing runs. `workers`: 1, or 0 in the tests (this process); more could run a job before the A0 it reads."""
    if workers > 1:
        raise ValueError("the jobs run in order")
    list_, before = jobs_of(k, scope), key(k)
    missing = [(f"{name}_p{path}", _start, (function, x)) for (name, path), x in list_.items() if not x["target"].exists()]
    log(f"[same goods] {len(list_)} runs are valid, {len(missing)} missing; {len({x['v'] for x in list_.values()})} separate vectors, "
        f"{len(scope.paths)} paths; key {before}; free memory {infrastructure.free_memory_gb():.1f} GB")
    if missing:
        infrastructure.in_pool("same goods", missing, workers, log)
    if key(runner.Runner(k.folder, data_key=k.data_key)) != before:
        raise RuntimeError("the code or the data changed while the run was going on; start the run again")
    return list_


def collect(k: runner.Runner, scope: Scope, list_: Mapping[tuple[str, int], Mapping]) -> dict:
    """`same_goods.json` from the stored runs."""
    record: dict[str, dict[int, dict]] = {}
    for (name, path), x in list_.items():
        record.setdefault(name, {})[path] = read_json(x["target"])
    record |= {name: record[original] for name, original in SAME_DAYS.items()}

    def tables(name: str) -> dict[str, dict]:
        out = {}
        for g, chosen in GROUPS.items():
            a, b = ({y: same_goods.group(x, chosen) for y, x in record[i].items() if y in record[name]} for i in (name, "A0"))
            t = out[g] = aggregate.sales_table(a, b, scope.window)
            today = aggregate.sales_table(b, b, scope.window)["annual"]
            t["shipped_units_gap"] = aggregate.spread({y: t["annual"][y]["shipped_units"] - today[y]["shipped_units"] for y in a})
        return out

    sold = {name: tables(name) for name in ("A0", *NETWORKS, "one_day", "late_stores", ENGINE)}
    o, yearly_days = _measurements(k, scope)
    total = {name: sold[name]["total"] for name in NETWORKS}
    net = {name: aggregate.nets(o[name], total[name]) for name in NETWORKS}
    return {"scope": {"window": scope.window, "years": aggregate.years(scope.window), "paths": scope.paths, "cost": scope.cost},
            "checks": {"same_with_own_orders": [y for name, y in list_ if name == OWN], "same_as_sales_record": [f"{name}_p{y}" for (name, y), x in list_.items() if x.get("recorded")]},
            "continuous_orders": {y: {"orders": len(x["orders"]), "units": sum(sum(i["quantities"]) for i in x["orders"])} for y, x in record["A0"].items()},
            "sales": sold, "net": net,
            "comparison": {name: aggregate.compare(name, "A2", o, net, total, yearly_days, scope.window) for name in NETWORKS[1:]},
            "continuous_option_gap": {name: _option_gap(record[name], record["A0"]) for name in ("one_day", ENGINE)}}


def _measurements(k: runner.Runner, scope: Scope) -> tuple[dict, dict]:
    """The stored transport measurements of the networks and their yearly days; in the headline the cost is that of `run.json`."""
    chosen = k.calibration()["chosen"]
    list_ = [(name, path, runner.network_job(name, path, chosen)) for name in NETWORKS for path in scope.paths]
    o = runner._grouped(list_, k.read_measurements(scope.cost, [i for *_, i in list_]))
    if scope.cost == "headline":
        run_ = k.read_block("run", "collect")["arms"]
        for name, x in o.items():
            if any(run_[name]["cost"]["summary"][str(path)]["annual_cost_try"] != z.summary["annual_cost_try"] for path, z in x.items()):
                raise RuntimeError(f"{name}: the cost of the stored measurement is not that of run.json")
    window = k.windows[scope.cost]
    delivery = jobs.window_data(k.read, window).tables["delivery"]
    return o, {name: aggregate.year_days(x[scope.paths[0]], delivery, window) for name, x in o.items()}


def _option_gap(arm: Mapping[int, Mapping], today: Mapping[int, Mapping]) -> dict[str, dict[int, list[float]]]:
    """Continuous option -> path -> the gross profit gap to A0 in every yearly slice, the slice's total."""
    out: dict[str, dict[int, list[float]]] = {}
    for path, x in arm.items():
        a, b = (pd.DataFrame(i["continuous_option"]).set_index("option_id") for i in (x, today[path]))
        for option, row in (a - b).iterrows():
            out.setdefault(option, {})[path] = row.tolist()
    return out


def run(k: runner.Runner, scope: Scope, log: Callable[[str], None], function: Callable = same_goods.job, workers: int = 1) -> None:
    """Runs, collects, writes. If its input `run.json` is not fresh nothing runs."""
    k.read_block("run", "collect")
    _measurements(k, scope)
    list_ = measure(k, scope, log, function, workers)
    write_json({"key": result_key(k), "run_key": k.keys["run"], **collect(k, scope, list_)}, scope.folder / "same_goods.json")
    log("[same goods] same_goods.json written")


def main(argv: Sequence[str] | None = None) -> int:
    a = argparse.ArgumentParser(prog="python -m network_design.same_goods_runner", description=__doc__.split("\n")[0])
    a.add_argument("--trial", action="store_true", help="two months of the calibration year, path 0")
    scope = TRIAL if a.parse_args(argv).trial else FULL
    log, start = infrastructure.Log(scope.folder / "same_goods.log"), time.time()
    k = runner.Runner()
    log(f"same goods: {scope.window[0]} – {scope.window[1]}; pid {os.getpid()}; run {k.keys['run']}")
    try:
        run(k, scope, log)
    except Exception as x:
        log(f"[same goods] ERROR: {type(x).__name__}: {x}\n{traceback.format_exc()}the run stopped")
        return 1
    log(f"[same goods] done: {(time.time() - start) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
