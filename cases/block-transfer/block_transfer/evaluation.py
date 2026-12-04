import dataclasses
import hashlib
import json
import os
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
from retail_analytics import order, source

from .core import candidates as candidates_mod
from .core import data, weighting
from .core.parameters import Parameters
from .solvers import greedy, mip
from .solvers.plan import MOVE_COLUMNS, Plan, empty_moves

SOLVERS = {"greedy": greedy.solve, "mip": mip.solve}
PACKAGE_ROOT = Path(__file__).resolve().parent      # block_transfer/


def gap_pct(plan: Plan) -> float | None:
    """(bound − objective) / |objective| × 100, two decimals: the plan is at most this
    many per cent from the optimum. None for a plan without a bound (greedy, an
    unreadable log) or a zero objective."""
    if plan.bound is None or not plan.objective:
        return None
    return round((plan.bound - plan.objective) / abs(plan.objective) * 100, 2)


def summarise(plan: Plan, p: Parameters) -> dict:
    h = plan.moves
    route_count = len(h.groupby(["donor", "receiver"], observed=True)) if len(h) else 0
    return {
        "option_count": int(len(h)),
        "units_moved": int(h.units.sum()) if len(h) else 0,
        "route_count": int(route_count),
        "stores_emptied": int(h.donor.nunique()) if len(h) else 0,
        "net_gain_try": round(float(h.w.sum()) - route_count * p.route_fixed_cost_try, 2),
        "solve_time_s": round(plan.seconds, 3),
        "status": plan.status,
        "gap_pct": gap_pct(plan),
    }


def _source_trace(con: duckdb.DuckDBPyConnection) -> list:
    """The connection's data file: path, size, mtime. An in-memory connection (tests) gives "memory"."""
    path = con.execute(
        "select path from duckdb_databases() where database_name = current_database()"
    ).fetchone()[0]
    if not path:
        return ["memory"]
    stat = os.stat(path)
    return [str(Path(path).resolve()), stat.st_size, stat.st_mtime_ns]


# The sources that enter the solver. Measurement, story selection and preparation do
# not enter the plan: changing them must not needlessly invalidate the MIP cache
# (hours of solving). `ordering.py` does: it sets the candidates' row order and the
# model's group order.
SOLVER_SOURCES = ("core/**/*.py", "solvers/**/*.py", "evaluation.py", "ordering.py")
# The sources outside the package that enter the solver: the shared `source.py`
# (assortment cells and clean sales reach the candidates through `data.views`;
# ruling R6) and `order.py` (the canonical order's keys).
SHARED_SOURCES = (Path(source.__file__).resolve(), Path(order.__file__).resolve())


def code_digest(root: Path = PACKAGE_ROOT, extra: tuple[Path, ...] = SHARED_SOURCES) -> str:
    """sha256 of the relative path + content of the sources that enter the solver
    (`SOLVER_SOURCES`: core/, solvers/, evaluation.py, ordering.py; and `extra`: the
    shared `source.py` and `order.py`).

    So that the cache key changes when the formulation, the weighting, the candidate
    code or the shared views change. `extra` files enter as `shared/<name>`. Line
    endings are turned into LF: the same code gives the same digest in a Windows
    (CRLF) and a Linux working copy."""
    paths = {y for pattern in SOLVER_SOURCES for y in root.glob(pattern)}
    named = sorted((y.relative_to(root).as_posix(), y) for y in paths)
    named += sorted((f"shared/{Path(y).name}", Path(y)) for y in extra)
    digest = hashlib.sha256()
    for name, path in named:
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def cache_key(
    con: duckdb.DuckDBPyConnection, decision: date, p: Parameters, method: str, value: str
) -> str:
    """Digest of everything that decides the plan: the decision date, every parameter,
    the method, the value weighting, the v4 file's identity (path + size + mtime) and
    the code digest of the sources that enter the solver (`code_digest`)."""
    content = {
        "decision_date": decision.isoformat(),
        "parameters": dataclasses.asdict(p),
        "method": method,
        "value": value,
        "source": _source_trace(con),
        "code": code_digest(),
    }
    text = json.dumps(content, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read(cache: Path, key: str) -> Plan | None:
    """`<key>.json` is the write's last step: without it the record is incomplete and not read."""
    meta, moves = cache / f"{key}.json", cache / f"{key}.parquet"
    if not (meta.exists() and moves.exists()):
        return None
    info = json.loads(meta.read_text(encoding="utf-8"))
    df = pd.read_parquet(moves)
    return Plan(
        moves=df if len(df) else empty_moves(),
        status=info["status"],
        seconds=info["seconds"],
        counters=info["counters"],
        objective=info["objective"],
        bound=info.get("bound"),
    )


def _write(cache: Path, key: str, plan: Plan) -> None:
    """Moves first, the metadata last; both through a temporary file and a replace."""
    cache.mkdir(parents=True, exist_ok=True)
    moves, meta = cache / f"{key}.parquet", cache / f"{key}.json"
    temp = moves.with_suffix(".parquet.writing")
    plan.moves[MOVE_COLUMNS].reset_index(drop=True).to_parquet(temp, index=False)
    os.replace(temp, moves)
    info = {
        "status": plan.status,
        "seconds": plan.seconds,
        "counters": plan.counters,
        "objective": plan.objective,
        "bound": plan.bound,
    }
    temp = meta.with_suffix(".json.writing")
    temp.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, meta)


def pipeline(
    con: duckdb.DuckDBPyConnection,
    decision: date,
    p: Parameters,
    method: str,
    cache: Path | None = None,
    value: str = "revenue",
) -> tuple[Plan, dict]:
    """Views → candidates → weighting → solver → summary. The one door for the
    scenarios and the tests.

    With `cache`, the plan is kept as `cache/<key>.parquet` (moves) and `.json`
    (status, time, counters, objective); a second call with the same key does not run
    the solver. A plan with status "error" is not kept. Key: `cache_key`.
    """
    data.views(con, decision)
    key = cache_key(con, decision, p, method, value) if cache is not None else None
    plan = _read(Path(cache), key) if key else None
    if plan is None:
        df = weighting.weigh(candidates_mod.generate(con, decision, p), p, value=value)
        capacity = candidates_mod.capacity_gap(con, decision, peak_weeks=p.peak_weeks)
        plan = SOLVERS[method](df, capacity, p)
        if key and plan.status != "error":      # an error is not a lasting result; not kept
            _write(Path(cache), key, plan)
    return plan, summarise(plan, p)
