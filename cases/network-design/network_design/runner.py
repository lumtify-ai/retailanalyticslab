"""The runner: measures the arms and stores them; chooses in 2023, measures the headline period, collects the `run.json` the report reads.

    cd cases/network-design
    ..\\..\\.venv\\Scripts\\python -m network_design.runner calibrate headline mondays sensitivity collect

The blocks, in this order:

- `calibrate`: CAL only, path 0; the sales simulation ends on the last day of CAL. A1's limit, the cheap assignment of every network under
  both rules, the stores that are late in the unannounced delay, the cost and gross profit of the candidates, the headline network
  → `output/calibration.json`.
- `headline`: first all the sales scenarios are built; if one cannot be run it stops before anything is measured. Then A0, path 0; if its
  last leg does not give the published record the run stops. Then the cost of all the arms on `PATHS`, and last the sales runs: the
  ladder, "every store in 1 day" and "late stores" on `PATHS`, the other vectors on path 0. Arms with the same days share one run.
- `mondays`: the check with the route methods. The limit of K3, K5 and K5_load is chosen on the Mondays of CAL, path 0; those of HEADLINE,
  with A0 and A2, are measured on `PATHS` → `output/mondays.json`.
- `sensitivity`: HEADLINE, path 0. Tariff factor × the ladder, volume factor × the networks (fast assignment) × the two rules.
- `collect`: the details of the articles (`details`) are measured, what is stored is collected (`aggregate`) → `output/run.json`.

**Storage.** One file per job; its name carries the job's inputs, its folder the digest of the code and the data (`keys`): when the code or
the data changes the old file is not read. Comments and docstrings do not count as code. Files are written under a temporary name and put
in place; a run that was killed goes on from where it stopped with the same command. An error stops the run: it is written to the log, exit
code 1.

**Memory.** A sales worker keeps the world in memory, up to 7 GB per run; the number of workers is worked out from the free memory when the
run starts (`sales_workers`). The heavy blocks run one after the other, a second runner is not started at the same time.
"""

from __future__ import annotations

import argparse
import os
import pkgutil
import sys
import time
import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

import pandas as pd
import route_optimisation

from . import aggregate, assignment, choice, details, infrastructure, inputs, jobs, sales_engine, sales_job, transport
from . import constants as c
from . import engine as e
from .arms import ARMS, CANDIDATES, CHEAP, CONTROLS, FAST, LADDER, prepare_data
from .engine import EN_LAYER, MEASUREMENT_MODULES, PART_LOAD, PART_LOAD_THRESHOLD_KM, data_identity
from .infrastructure import code_digest, digest, read_json, write_json
from .jobs import NetworkJob
from .measure import Arm, Measurement, day_vector
from .sales_job import Vector

OUTPUT = Path(__file__).resolve().parents[1] / "output"
WINDOWS = {"cal": c.CAL, "headline": c.HEADLINE}
WORKERS = {"network": 4, "mondays": 10}
SALES_GB, SALES_SHARE, SALES_MOST = 9, 0.7, 3
ROUTE_ARMS = ("K3", "K5")  # the methods whose plan is stored; K5_load is converted from K5's plan
PARAMETERS = ("CAL", "HEADLINE", "PATHS", "LIMIT_GRID", "LIMIT_SHARE", "TIE_SHARE", "LATE_SHARE", "MONDAY_GRID", "DAY_THRESHOLD",
              "DISPATCH_THRESHOLD", "ANKARA_CROSS_DOCK", "TARIFF_FACTORS", "VOLUME_FACTORS")


def _modules_of(package: str, leave_out: Sequence[str] = ()) -> str:
    """The digest of all the modules of a package but `leave_out`."""
    path = __import__(package, fromlist=["__path__"]).__path__
    return code_digest(package, [m.name for m in pkgutil.iter_modules(path) if m.name not in leave_out])


def keys(data_key: str | None = None) -> dict[str, str]:
    """The freshness keys: network measurements, sales runs, route plans and their measurements, `mondays.json` (`mondays_block`: also the
    code that chooses the limit), details, `calibration.json`, `run.json`. Without `data_key` it is the digest of the layer."""
    data = data_key or data_identity()
    engine_ = digest(code_digest("perakende_veri.lojistik", [m.rsplit(".", 1)[1] for m in MEASUREMENT_MODULES]), code_digest("network_design", ["engine"]))
    measurement = digest(code_digest("network_design", ["constants", "inputs", "transport", "assignment", "measure", "arms", "jobs"]), engine_, data)
    simulation, loop = sales_engine.SIMULATION_PACKAGES
    sales = digest(code_digest("network_design", ["sales", "sales_engine", "sales_job"]), repr(c.DEMAND_SEED_BASE),
                   _modules_of(simulation, sales_engine.PUBLISHING_MODULES), _modules_of(loop))
    route = digest(code_digest("network_design", ["inputs", "transport", "mondays", "jobs"]), engine_, data,
                   code_digest("route_optimisation", [m.name for m in pkgutil.iter_modules(route_optimisation.__path__) if m.name not in ("runner", "story")]))
    mondays = digest(route, code_digest("network_design", ["measure"]))
    mondays_block = digest(mondays, code_digest("network_design", ["constants", "choice", "runner"]))
    details_ = digest(measurement, code_digest("network_design", ["details"]))
    calibration = digest(measurement, sales, code_digest("network_design", ["choice", "aggregate", "runner"]))
    return {"measurement": measurement, "sales": sales, "route": route, "mondays": mondays, "mondays_block": mondays_block,
            "details": details_, "calibration": calibration, "run": digest(calibration, mondays_block, details_)}


def sales_workers(free_gb: float) -> int:
    return max(1, min(SALES_MOST, int(SALES_SHARE * free_gb // SALES_GB)))


def published(window) -> dict[str, float]:
    """In the published record (path 0) Lumoda's cost of trucks and of part load, period totals."""
    start, end = map(pd.Timestamp, window)

    def read(name: str, *columns: str) -> pd.DataFrame:
        return pd.read_parquet(EN_LAYER / f"{name}.parquet", columns=["date", *columns],
                               filters=[("date", ">=", start), ("date", "<=", end)])
    plan = read("lumoda_route", "delivery_id", "vehicle_type")
    t = read("delivery", "delivery_id", "destination", "pallets")
    t = t[t.delivery_id.isin(plan.delivery_id[plan.vehicle_type == PART_LOAD])]
    m = pd.read_parquet(EN_LAYER / "distance.parquet").query("source == 'DC'").set_index("destination").road_km
    tariff = pd.read_parquet(EN_LAYER / "part_load_tariff.parquet")
    return {"truck": float(read("lumoda_route_cost", "cost_try").cost_try.sum()),
            "part_load": float(e.part_load_cost(t.pallets.to_numpy(), t.destination.map(m).to_numpy(), tariff).sum())}


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class Runner:
    """With `workers` 0 the jobs run in this process (tests); if it is not given, `WORKERS` and `sales_workers`. `read` gives the layer,
    `sales_run` the sales record of a vector, `published_` the cost A0 must give in the window; if it is `None` nothing is compared."""

    def __init__(self, folder: Path = OUTPUT, workers: int | None = None, read: jobs.Read = inputs.read, sales_run: Callable = sales_job.full_run,
                 published_: Callable | None = published, data_key: str | None = None, windows: Mapping | None = None,
                 log: Callable[[str], None] = lambda text: None):
        self.folder, self.workers, self.read, self.sales_run, self.published, self.log = Path(folder), workers, read, sales_run, published_, log
        self.windows, self.data_key = dict(windows or WINDOWS), data_key
        self.keys = keys(data_key)

    def freshness(self, name: str) -> None:
        """Stops if the code or the data changed after the run started: workers read the modules from disk again, and their results would be
        written under the old key."""
        if keys(self.data_key)[name] != self.keys[name]:
            raise RuntimeError(f"the code or the data changed while the run was going on ({name}); start the run again")

    def run(self, block: str, key: str, workers: int, jobs_: Iterable[tuple[Path, Callable, tuple]]) -> None:
        """(the file that is there when done, function, its arguments before the file): runs the jobs without a file, each file once."""
        jobs_ = {y: (f, arguments) for y, f, arguments in jobs_}
        missing = [(y.stem, f, (*arguments, y)) for y, (f, arguments) in jobs_.items() if not y.exists()]
        self.log(f"[{block}] {len(jobs_)} jobs, {len(missing)} missing")
        if missing:
            self.freshness(key)
            infrastructure.in_pool(block, missing, workers if self.workers is None else self.workers, self.log)
            self.freshness(key)

    def _path(self, kind: str, key: str, *parts: str) -> Path:
        return self.folder.joinpath(kind, self.keys[key], *parts)

    # --- network measurements ---

    def _measurement_path(self, window: str, job: NetworkJob) -> Path:
        return self._path("measurement", "measurement", window, job.file)

    def measure(self, block: str, window: str, jobs_: Sequence[NetworkJob]) -> list[Measurement]:
        """Measures the missing ones, reads them all."""
        self.run(block, "measurement", WORKERS["network"], [(self._measurement_path(window, i), jobs.network_job, (self.read, self.windows[window], i))
                                                            for i in jobs_])
        return self.read_measurements(window, jobs_)

    def read_measurements(self, window: str, jobs_: Sequence[NetworkJob]) -> list[Measurement]:
        """The stored measurements; for a missing one `FileNotFoundError`."""
        return [jobs.read_measurement(self._measurement_path(window, i)) for i in jobs_]

    def assignments(self) -> dict[str, dict]:
        """The assignments of the arms with the cheap assignment, built in CAL (`jobs.assignment_job`)."""
        names = {name: self._path("assignment", "measurement", f"{name}.json") for name, t in ARMS.items() if t.assignment == CHEAP}
        self.run("assignment", "measurement", WORKERS["network"], [(y, jobs.assignment_job, (self.read, self.windows["cal"], ARMS[name])) for name, y in names.items()])
        return {name: read_json(y) for name, y in names.items()}

    # --- sales ---

    def _sales_path(self, window: str, v: Vector, path: int) -> Path:
        return self._path("sales", "sales", self.windows[window][1], f"{v.identity}_p{path}.json")

    def sales(self, block: str, window: str, requests: Mapping[str, tuple[Vector, Sequence[int]]]) -> dict[str, dict[int, dict]]:
        """Runs the requests name -> (vector, paths) in path order; the same vector and path once."""
        last = self.windows[window][1]
        list_ = sorted(((path, v) for v, paths in requests.values() for path in paths), key=lambda x: x[0])
        workers = sales_workers(free := infrastructure.free_memory_gb())
        self.log(f"[{block}] free memory {free:.1f} GB, {workers} sales workers")
        self.run(block, "sales", workers, [(self._sales_path(window, v, path), sales_job.sales_job, (self.sales_run, v, last, path)) for path, v in list_])
        return self.read_sales(window, requests)

    def read_sales(self, window: str, requests: Mapping[str, tuple[Vector, Sequence[int]]]) -> dict[str, dict[int, dict]]:
        record = {name: {path: read_json(self._sales_path(window, v, path)) for path in paths} for name, (v, paths) in requests.items()}
        pairs = {(v.identity, k["signature"]) for name, (v, _) in requests.items() for k in record[name].values()}
        if not len(pairs) == len({a for a, _ in pairs}) == len({b for _, b in pairs}):
            raise RuntimeError("the signature of the sales record does not match the requested vector one to one")
        return record

    # --- the files of the blocks ---

    def write(self, name: str, d: dict, key: str | None = None) -> None:
        """Without `key` it is the name of the file."""
        self.freshness(key or name)
        write_json({"key": self.keys[key or name], **d}, self.folder / f"{name}.json")

    def read_block(self, name: str, block: str, key: str | None = None) -> dict:
        """`output/<name>.json`; if it is not there `FileNotFoundError`, if it was written with other code or data `ValueError`."""
        y = self.folder / f"{name}.json"
        if not y.exists():
            raise FileNotFoundError(f"{y} is not there: first the block `{block}`")
        if (d := read_json(y))["key"] != self.keys[key or name]:
            raise ValueError(f"{y} was written with other code or data: `{block}` has to run again")
        return d

    def calibration(self) -> dict:
        return self.read_block("calibration", "calibrate")


# ---------------------------------------------------------------------------
# calibrate
# ---------------------------------------------------------------------------


def network_job(name: str, path: int, chosen: Mapping, **extra) -> NetworkJob:
    """The arm's job, with the limit and the assignment the calibration chose. `chosen`: `limit`, `assignment` (arm -> store ->
    facility)."""
    t = ARMS[name]
    return NetworkJob(t, path, chosen["limit"] if t.rule == "limit" else None,
                      tuple(sorted(chosen["assignment"][name].items())) if t.assignment == CHEAP else None, **extra)


def _vector(o: Measurement, late: Mapping[str, int] | None = None) -> Vector:
    return Vector.build(dict(zip(o.stores.store_id, o.stores.target_days)), late)


def block_calibrate(k: Runner) -> None:
    grid = k.measure("calibrate limit", "cal", [NetworkJob(ARMS["A1"], 0, limit=km) for km in c.LIMIT_GRID])
    limit_try = {km: o.summary["annual_cost_try"] for km, o in zip(c.LIMIT_GRID, grid)}
    assignments = k.assignments()
    chosen = {"limit": choice.choose_limit(limit_try), "assignment": {name: a["assignment"] for name, a in assignments.items()}}
    o = dict(zip(ARMS, k.measure("calibrate network", "cal", [network_job(name, 0, chosen) for name in ARMS])))
    record = k.sales("calibrate sales", "cal", {name: (_vector(o[name]), (0,)) for name in ("A0", *CANDIDATES)})
    sold = {name: aggregate.sales_table(record[name], record["A0"], k.windows["cal"]) for name in CANDIDATES}
    net = {name: aggregate.nets({0: o[name]}, sold[name]) for name in CANDIDATES}
    candidates = aggregate.candidate_table(o, net, sold)
    chosen |= {"late_stores": choice.late_stores(o["A0"].stores, o["A2"].stores), "network": choice.choose_network({name: x["net"] for name, x in candidates.items()})}
    k.write("calibration", {"window": k.windows["cal"], "chosen": chosen, "limit_try": limit_try, "candidates": candidates,
                            "assignments": {name: {x: y for x, y in a.items() if x != "assignment"} for name, a in assignments.items()},
                            "arms": {name: {"summary": x.summary, "facilities": x.facilities.to_dict("records")} for name, x in o.items()}})
    k.log(f"[calibrate] limit {chosen['limit']} km; late {len(chosen['late_stores'])} stores; network {chosen['network']}; net, TRY m: "
          + ", ".join(f"{name} {x['net'] / 1e6:.2f}" for name, x in candidates.items()))


# ---------------------------------------------------------------------------
# headline
# ---------------------------------------------------------------------------


def anchor(k: Runner, a0: Measurement) -> dict | None:
    """A0's last leg on path 0 is the published record; if it is not, the measurement cannot be trusted for any arm."""
    if k.published is None:
        return None
    x = {"measured": {"truck": a0.summary["period_truck_try"], "part_load": a0.summary["period_part_load_try"]},
         "published": k.published(k.windows["headline"])}
    for name, tl in x["published"].items():
        if abs(x["measured"][name] - tl) > 1e-9 * tl:
            raise RuntimeError(f"A0's {name} cost {x['measured'][name]}, published {tl}")
    return x


def _headline_jobs(chosen: Mapping) -> list[tuple[str, int, NetworkJob]]:
    return [(name, path, network_job(name, path, chosen)) for name in ARMS for path in c.PATHS]


def _grouped(list_: Sequence[tuple[str, int, NetworkJob]], measurements: Sequence[Measurement]) -> dict[str, dict[int, Measurement]]:
    out: dict[str, dict[int, Measurement]] = {}
    for (name, path, _), o in zip(list_, measurements, strict=True):
        out.setdefault(name, {})[path] = o
    return out


def day_vectors(k: Runner, chosen: Mapping) -> dict[str, Vector]:
    """The days every arm gives the stores, without measuring: a day does not look at the transport rule."""
    data = jobs.window_data(k.read, k.windows["headline"])
    out = {}
    for name, t in ARMS.items():
        v = prepare_data(t, data)
        a = chosen["assignment"][name] if t.assignment == CHEAP else assignment.fast(t.facilities, v) if t.assignment == FAST else None
        out[name] = Vector.build(dict(day_vector(Arm(name, t.facilities, transport.lumoda, a), v)))
    return out


def sales_requests(arms_: Mapping[str, Vector], late_stores: Sequence[str]) -> dict[str, tuple[Vector, Sequence[int]]]:
    """The ladder and the two main bounding runs on every path, the others on path 0. An arm whose vector runs on every path is read on
    them too."""
    today = arms_["A0"]
    stores = [m for m, _ in today.days]
    vector = dict(arms_) | {
        "one_day": Vector.build(dict.fromkeys(stores, 1)), "late_stores": Vector.build(dict(today.days), dict.fromkeys(late_stores, 1)),
        "three_days": Vector.build(dict.fromkeys(stores, 3)), "all_late": Vector.build(dict(today.days), dict.fromkeys(stores, 1))}
    main_ = {vector[name] for name in (*LADDER, "one_day", "late_stores")}
    return {name: (v, c.PATHS if v in main_ else (0,)) for name, v in vector.items()}


def block_headline(k: Runner) -> None:
    chosen = k.calibration()["chosen"]
    days = day_vectors(k, chosen)
    requests = sales_requests(days, chosen["late_stores"])  # a scenario that cannot be run fails here
    k.log(f"[headline] {len(requests)} sales scenarios are valid, {len({v for v, _ in requests.values()})} separate vectors, "
          f"{len({(v, y) for v, paths in requests.values() for y in paths})} runs; the longest delivery "
          f"{max(g for v, _ in requests.values() for _, g in v.days)} days")
    anchor(k, k.measure("headline anchor", "headline", [network_job("A0", 0, chosen)])[0])
    list_ = _headline_jobs(chosen)
    o = _grouped(list_, k.measure("headline network", "headline", [i for *_, i in list_]))
    if different := [name for name, x in o.items() if _vector(x[0]) != days[name]]:
        raise RuntimeError(f"the days of the measured arm are not the same as its scenario's: {different}")
    k.sales("headline sales", "headline", requests)


# ---------------------------------------------------------------------------
# mondays
# ---------------------------------------------------------------------------


def _measure_mondays(k: Runner, window: str, requests: Sequence[tuple[str, int]], paths: Sequence[int]) -> dict[tuple[str, int], dict]:
    """(method, limit) -> measurement; first the missing daily plans."""
    p, days = k.windows[window], jobs.all_mondays(k.windows[window])
    served = days[days.isin(jobs.window_data(k.read, p).tables["delivery"].date)]

    def plans(arm: str, limit: int) -> list[Path]:
        return [k._path("plan", "route", f"{arm}_l{limit}", f"{g:%Y-%m-%d}.parquet") for g in served]

    needed = dict.fromkeys((arm.removesuffix("_load"), limit) for arm, limit in requests if arm.removesuffix("_load") in ROUTE_ARMS)
    k.run(f"mondays plan {window}", "route", WORKERS["mondays"],
          [(y, jobs.plan_job, (k.read, p, arm, g, limit)) for arm, limit in needed for g, y in zip(served, plans(arm, limit))])
    file = {x: k._path("mondays", "mondays", "_".join(p), f"{x[0]}_l{x[1]}_p{len(paths)}.json") for x in requests}
    k.run(f"mondays measurement {window}", "mondays", WORKERS["network"], [
        (y, jobs.mondays_job, (k.read, p, arm, limit, plans(arm.removesuffix("_load"), limit) if arm not in ("A0", "A2") else (), tuple(paths)))
        for (arm, limit), y in file.items()])
    return {x: read_json(y) for x, y in file.items()}


def block_mondays(k: Runner) -> None:
    methods = (*ROUTE_ARMS, "K5_load")
    threshold = PART_LOAD_THRESHOLD_KM
    cal = _measure_mondays(k, "cal", [("A0", threshold), ("A2", threshold), *((arm, km) for arm in methods for km in c.MONDAY_GRID)], (0,))
    tl = {arm: {km: cal[arm, km]["paths"]["0"]["period_try"] for km in c.MONDAY_GRID} for arm in methods}
    limit = {arm: choice.monday_limit(t) for arm, t in tl.items()}
    headline = _measure_mondays(k, "headline", [("A0", threshold), ("A2", threshold), *limit.items()], c.PATHS)
    k.write("mondays", {"threshold": threshold, "limit": limit, "limit_try": tl, "cal": {f"{arm}_{km}": x for (arm, km), x in cal.items()},
                        "headline": {arm: x for (arm, _), x in headline.items()}}, "mondays_block")
    k.log(f"[mondays] limits {limit}")


# ---------------------------------------------------------------------------
# sensitivity and collect
# ---------------------------------------------------------------------------

VOLUME_ARMS = ("A0", "A2", *(name for name, t in (LADDER | CONTROLS).items() if t.assignment == FAST and len(t.facilities) == 2))


def _sensitivity_jobs(chosen: Mapping) -> dict[tuple[str, float, str], NetworkJob]:
    return {("tariff", x, name): network_job(name, 0, chosen, tariff=x) for x in c.TARIFF_FACTORS for name in LADDER} | {
        ("volume", x, name): network_job(name, 0, chosen, volume=x) for x in c.VOLUME_FACTORS for name in VOLUME_ARMS}


def block_sensitivity(k: Runner) -> None:
    k.measure("sensitivity", "headline", list(_sensitivity_jobs(k.calibration()["chosen"]).values()))


def block_collect(k: Runner) -> None:
    cal = k.calibration()
    mondays, chosen, window = k.read_block("mondays", "mondays", "mondays_block"), cal["chosen"], k.windows["headline"]
    list_ = _headline_jobs(chosen)
    o = _grouped(list_, k.read_measurements("headline", [i for *_, i in list_]))
    requests = sales_requests({name: _vector(x[0]) for name, x in o.items()}, chosen["late_stores"])
    record = k.read_sales("headline", requests)
    sensitivity = _sensitivity_jobs(chosen)
    sensitive: dict = {"tariff": {}, "volume": {}}
    for (kind, factor, name), x in zip(sensitivity, k.read_measurements("headline", list(sensitivity.values()))):
        sensitive[kind].setdefault(f"{factor:g}", {})[name] = aggregate.sensitivity_row(x)
    y = k._path("details", "details", "details.json")
    k.run("details", "details", 1, [(y, details.details_job, (k.read, window))])
    details_ = read_json(y)

    sold = {name: aggregate.sales_table(x, record["A0"], window) for name, x in record.items()}
    net = {name: aggregate.nets(x, sold[name]) for name, x in o.items()}
    a2 = aggregate.spread({path: x.summary["annual_cost_try"] for path, x in o["A2"].items()})["median"]
    delivery = jobs.window_data(k.read, window).tables["delivery"]
    yearly_days = {name: aggregate.year_days(x[0], delivery, window) for name, x in o.items()}
    first_year = pd.Timestamp(window[0]).year
    k.write("run", {
        "keys": k.keys, "parameters": {name: getattr(c, name) for name in PARAMETERS} | {"PART_LOAD_THRESHOLD_KM": PART_LOAD_THRESHOLD_KM},
        "window": {"start": window[0], "end": window[1], "days": len(pd.date_range(*window)), "years": aggregate.years(window)},
        "anchor": anchor(k, o["A0"][0]), "calibration": cal,
        "arms": {name: {"facilities": ARMS[name].facilities, "rule": ARMS[name].rule, "assignment": ARMS[name].assignment, "cross_dock": ARMS[name].cross_dock,
                        "cost": aggregate.cost_table(x, window)} for name, x in o.items()},
        "sales": {name: {"identity": requests[name][0].identity, **x} for name, x in sold.items()},
        "net": net,
        "comparison": {name: aggregate.compare(name, aggregate.compared_with(name), o, net, sold, yearly_days, window) for name in ARMS if name != "A0"},
        "day_value": {name: aggregate.day_value(sold[name], o["A0"][0].summary["repl_days"] - g, [x - g for x in yearly_days["A0"]])
                      for name, g in (("one_day", 1), ("three_days", 3))},
        "candidate_pairs": aggregate.pairs(CANDIDATES, net, a2),
        "part_load": aggregate.part_load_saving(o, sold["late_stores"], details_),
        "sensitivity": sensitive, "mondays": {name: x for name, x in mondays.items() if name != "key"}, "details": details_,
        "demo": aggregate.demo(o, net, sold),
        "store_gross_profit_gap": {name: aggregate.store_gross_profit(x[0], record["A0"][0], first_year) for name, x in record.items()},
    })
    k.log("[collect] run.json written")


BLOCKS = {"calibrate": block_calibrate, "headline": block_headline, "mondays": block_mondays, "sensitivity": block_sensitivity, "collect": block_collect}


def main(argv: list[str] | None = None) -> int:
    a = argparse.ArgumentParser(prog="python -m network_design.runner", description=__doc__.split("\n")[0])
    a.add_argument("blocks", nargs="+", choices=list(BLOCKS))
    a.add_argument("--folder", type=Path, default=OUTPUT)
    a = a.parse_args(argv)
    log = infrastructure.Log(a.folder / "run.log")
    k = Runner(a.folder, log=log)
    log(f"run: {' '.join(a.blocks)}; pid {os.getpid()}; measurement {k.keys['measurement']}, sales {k.keys['sales']}")
    for name in a.blocks:
        start = time.time()
        try:
            BLOCKS[name](k)
        except Exception as x:
            log(f"[{name}] ERROR: {type(x).__name__}: {x}\n{traceback.format_exc()}the run stopped")
            return 1
        log(f"[{name}] done: {(time.time() - start) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
