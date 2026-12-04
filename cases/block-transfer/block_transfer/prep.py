"""The case's preparation: `python -m block_transfer.prep`.

Writes the Simple estimator's loss in the measurement window
(`[decision, decision + 7·measure_weeks days)`). Three steps, each to its own file:

    daily        daily.parquet              the 2023-01-01 .. 2025-12-31 daily table
                                            (`retail_analytics.prepare.write_daily`)
    multipliers  multipliers.pkl            the multipliers, from the in-stock days of
                                            2023–2024 only
    simple       lost_sales_simple.parquet  Simple: `fit` with the in-stock days of the
                                            whole window (the lost-sales case's pool),
                                            `predict` and the loss only on the
                                            `out_of_stock`/`sold_out` rows of the
                                            measurement window; no cause tree
                                            (`with_causes=False`)

The pool and the multiplier inputs are the lost-sales case's; so the `lost_sales`
values inside the window equal, row for row, those of the lost-sales case's Simple
table.

Cache: a step whose file exists is skipped; if a step runs, the steps after it run
too (`--rebuild` runs all). `source.json` records which v4 file, which decision date
and which measurement weeks the output was built from; if one of them changed, every
output in the directory is deleted and rebuilt. `read_loss` makes the same check when
reading: a stale output does not silently give a wrong number, it raises a
`RuntimeError` naming the command to run.

`timing.json`: seconds per step (`perf_counter`) and the summary the shared step
returns. Peak memory is not recorded (psutil is not a dependency of this case).
"""

import argparse
import gc
import json
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from retail_analytics import source
from retail_analytics.prepare import write_daily, write_lost_sales, write_multipliers

from block_transfer.core.data import decision_date
from block_transfer.core.parameters import Parameters

SPAN = (date(2023, 1, 1), date(2025, 12, 31))       # as in the lost-sales case
LEARN_END = date(2024, 12, 31)                      # the multipliers learn from 2023–2024
ESTIMATOR = "simple"

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "output"

STEPS = ("daily", "multipliers", "simple")          # in dependency order (each depends on the earlier ones)
FILES = {"daily": "daily.parquet", "multipliers": "multipliers.pkl",
         "simple": "lost_sales_simple.parquet"}
COMMAND = "cd cases/block-transfer && ..\\..\\.venv\\Scripts\\python -m block_transfer.prep"


def window(decision: date, weeks: int) -> tuple[date, date]:
    """The measurement window `[decision, decision + 7·weeks days)`; the second end is
    not included. Measurement (task 7) and this step use the same definition."""
    return decision, decision + timedelta(days=7 * weeks)


def _fingerprint(db: Path) -> dict:
    """The v4 file's identity: absolute path, size, mtime (ns)."""
    info = db.stat()
    return {"path": str(db.resolve()), "size": info.st_size, "mtime_ns": info.st_mtime_ns}


def _source(db: Path, decision: date, measure_weeks: int) -> dict:
    return {"db": _fingerprint(db), "decision_date": decision.isoformat(),
            "measure_weeks": measure_weeks}


def _connection_file(con) -> Path | None:
    """The DuckDB file the connection opened; `None` for an in-memory connection."""
    rows = con.execute(
        "select path from duckdb_databases() where not internal and path is not null").fetchall()
    return Path(rows[0][0]) if rows else None


def read_loss(output: Path, con, decision: date, measure_weeks: int) -> pd.DataFrame:
    """The `lost_sales_simple` rows (the `out_of_stock`/`sold_out` days of the
    measurement window).

    `RuntimeError` if the output is missing or was built for another decision date,
    measurement weeks or v4 file (`source.json`); the message names the command to
    run. If `con` is in memory (no file), the v4 file cannot be compared; only the
    decision date and the weeks are checked."""
    output = Path(output)
    source_path, loss_path = output / "source.json", output / FILES["simple"]
    if not source_path.exists() or not loss_path.exists():
        raise RuntimeError(f"{loss_path} does not exist. Run first: {COMMAND}")
    recorded = json.loads(source_path.read_text(encoding="utf-8"))
    expected = {"decision_date": decision.isoformat(), "measure_weeks": measure_weeks}
    if {k: recorded.get(k) for k in expected} != expected:
        raise RuntimeError(
            f"{output} was built for decision date {recorded.get('decision_date')}, "
            f"{recorded.get('measure_weeks')} measurement weeks; asked for decision date "
            f"{expected['decision_date']}, {measure_weeks} weeks. Run: {COMMAND}")
    db = _connection_file(con)
    if db is not None and recorded.get("db") != _fingerprint(db):
        raise RuntimeError(f"{output} was built from another v4 file ({recorded.get('db')}); "
                           f"now {db}. Run: {COMMAND}")
    return pd.read_parquet(loss_path)


def _parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m block_transfer.prep",
                                description=__doc__.split("\n")[0])
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                   help=f"output directory (default {DEFAULT_OUTPUT})")
    p.add_argument("--db", type=Path, default=source.DEFAULT_PATH,
                   help=f"v4 DuckDB file (default {source.DEFAULT_PATH})")
    p.add_argument("--rebuild", action="store_true",
                   help="recompute existing outputs too")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    a = _parse(argv)
    output: Path = a.output
    output.mkdir(parents=True, exist_ok=True)
    path = {name: output / file for name, file in FILES.items()}
    timing_path = output / "timing.json"
    timing = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else {}
    timing.setdefault("steps", {})
    timing["measurement"] = "seconds: perf_counter; peak memory not recorded"

    def write_timing():
        timing_path.write_text(json.dumps(timing, ensure_ascii=False, indent=2), encoding="utf-8")

    measure_weeks = Parameters().measure_weeks
    con = source.connect(a.db)           # a clear error here if the file is missing
    try:
        decision = decision_date(con, measure_weeks=measure_weeks)
        target = window(decision, measure_weeks)
        # outputs built from another v4 file, decision date or measurement weeks are invalid
        source_path = output / "source.json"
        trace = _source(Path(a.db), decision, measure_weeks)
        old = json.loads(source_path.read_text(encoding="utf-8")) if source_path.exists() else None
        if old != trace:
            for step in STEPS:
                if path[step].exists():
                    print(f"{step}: invalid, deleting ({path[step]})", flush=True)
                    path[step].unlink()
                timing["steps"].pop(step, None)
            source_path.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")

        earlier_ran = False
        for step in STEPS:
            if path[step].exists() and not a.rebuild and not earlier_ran:
                print(f"{step}: exists, skipped ({path[step]})", flush=True)
                continue
            print(f"{step}: starting", flush=True)
            t0 = time.perf_counter()
            if step == "daily":
                info = {"row_count": write_daily(con, path["daily"], SPAN)}
            elif step == "multipliers":
                info = {"row_count": write_multipliers(con, path["daily"], path["multipliers"], LEARN_END)}
            else:
                info = write_lost_sales(con, ESTIMATOR, path["daily"], path["multipliers"],
                                        path["simple"], target_range=target, with_causes=False)
            seconds = time.perf_counter() - t0
            gc.collect()
            earlier_ran = True
            timing["steps"][step] = {"elapsed_s": round(seconds, 1), **info}
            write_timing()
            print(f"{step}: {seconds:.1f} s, {info}", flush=True)
    finally:
        con.close()
    write_timing()
    return timing


if __name__ == "__main__":
    main()
