"""Builds every intermediate output of the case: `python -m stockout.prep`.

Steps (each written to its own file):

    daily        daily.parquet              `stock.daily_store` + `stock.daily_online`,
                                            2023-01-01 .. 2025-12-31, every eligible
                                            row (in-stock included). Built year by year
                                            and appended to the parquet file as row
                                            groups: the whole window is never in memory
                                            at once.
    multipliers  multipliers.pkl            `multipliers.learn`, with the in-stock days
                                            of 2023–2024 only (+ the `features` columns
                                            it needs)
    naive        lost_sales_naive.parquet   for each estimator: `fit` with the in-stock
    simple       lost_sales_simple.parquet  days of the whole window, `predict` on the
    ml           lost_sales_ml.parquet      `out_of_stock` and `sold_out` days of the
                                            whole window; `lost_sales.write_losses` on
                                            those rows only (R5), then
                                            `cause_tree.assign_causes`

Cache rules (dependencies: multipliers, naive, ml <- daily;
simple <- daily + multipliers):

    - A step whose file exists is skipped; `--rebuild` runs them all again, `--step NAME`
      (repeatable) runs only the chosen ones and forces them to be rebuilt.
    - A step that runs in this call makes its dependants run too (if they are chosen,
      or nothing is chosen); the files of dependants left out of a `--step` choice are
      DELETED (invalid), and the next call rebuilds them. So an output left over from
      an old input never sits beside a new input.
    - `source.json` records which v4 file the output was built from (absolute path,
      size, mtime). If `--db` differs, or `source.json` is missing, every output in the
      directory is deleted.

Columns of the lost-sales parquet files: the daily table's columns + `estimated_demand`,
`sales`, `lost_sales`, `lost_sales_plain`, `cause`, `opportunity`.

Memory: each step reads from parquet only the columns and rows it needs;
`features.add` computes only the columns the estimator reads; everything is released
between estimators (`gc.collect`). The hidden truth (`referee`) is not touched.

`timing.json`: seconds and peak memory per step. `peak_gb` is the largest process RSS
(the working set on Windows) sampled every 0.1 s during the step; `process_peak_gb` is
the process's peak working set up to the end of the step (psutil `peak_wset`; outside
Windows the sampled peak). A skipped step keeps its earlier record.
"""

import argparse
import gc
import json
import threading
import time
from datetime import date
from pathlib import Path

import pandas as pd
import psutil
from retail_analytics import source
from retail_analytics.prepare import write_daily, write_lost_sales, write_multipliers

WINDOW = (date(2023, 1, 1), date(2025, 12, 31))
LEARN_END = pd.Timestamp("2024-12-31")       # the multipliers learn from 2023–2024

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "output"

STEPS = ("daily", "multipliers", "naive", "simple", "ml")      # in dependency order
DEPENDENCIES = {"daily": (), "multipliers": ("daily",), "naive": ("daily",),
                "simple": ("daily", "multipliers"), "ml": ("daily",)}
FILES = {"daily": "daily.parquet", "multipliers": "multipliers.pkl",
         "naive": "lost_sales_naive.parquet", "simple": "lost_sales_simple.parquet",
         "ml": "lost_sales_ml.parquet"}


# ------------------------------------------------------------------ measurement

class _Meter:
    """A step's duration and the peak of the process's memory (a sampling thread)."""

    INTERVAL = 0.1   # s

    def __init__(self):
        self.process = psutil.Process()
        self.peak = 0
        self._stop = threading.Event()

    def _rss(self) -> int:
        return self.process.memory_info().rss

    def _sample(self) -> None:
        while not self._stop.wait(self.INTERVAL):
            self.peak = max(self.peak, self._rss())

    def __enter__(self):
        self.peak = self._rss()
        self.start = time.perf_counter()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, self._rss())
        self.seconds = time.perf_counter() - self.start
        info = self.process.memory_info()
        self.process_peak = max(getattr(info, "peak_wset", 0), self.peak)


_GB = 1024 ** 3


# ----------------------------------------------------------------- flow

def _parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m stockout.prep", description=__doc__.split("\n")[0])
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                   help=f"output directory (default {DEFAULT_OUTPUT})")
    p.add_argument("--db", type=Path, default=source.DEFAULT_PATH,
                   help=f"v4 DuckDB file (default {source.DEFAULT_PATH})")
    p.add_argument("--rebuild", action="store_true",
                   help="recompute existing outputs too")
    p.add_argument("--step", action="append", choices=STEPS,
                   help="(re)run only this step; repeatable. The files of dependent steps "
                        "left out of the choice are deleted")
    return p.parse_args(argv)


def _fingerprint(db: Path) -> dict:
    """The v4 file's identity: absolute path, size, mtime (ns)."""
    info = db.stat()
    return {"path": str(db.resolve()), "size": info.st_size, "mtime_ns": info.st_mtime_ns}


def _delete(path: dict[str, Path], timing: dict, steps) -> None:
    for step in steps:
        if path[step].exists():
            print(f"{step}: invalid, deleting ({path[step]})", flush=True)
            path[step].unlink()
        timing["steps"].pop(step, None)


def _dependants(steps: set[str]) -> set[str]:
    """The steps that depend (transitively) on `steps`, themselves excluded."""
    out: set[str] = set()
    for step in STEPS:                         # in dependency order: one pass is enough
        if any(d in steps or d in out for d in DEPENDENCIES[step]):
            out.add(step)
    return out - steps


def main(argv: list[str] | None = None) -> dict:
    a = _parse(argv)
    output: Path = a.output
    output.mkdir(parents=True, exist_ok=True)
    path = {name: output / file for name, file in FILES.items()}
    timing_path = output / "timing.json"
    timing = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else {}
    timing.setdefault("steps", {})
    timing["measurement"] = ("elapsed_s: perf_counter; peak_gb: the largest process RSS "
                             "(Windows working set) sampled every 0.1 s during the step; "
                             "process_peak_gb: the process's peak working set up to the "
                             "end of the step (psutil peak_wset)")

    def write_timing():
        timing_path.write_text(json.dumps(timing, ensure_ascii=False, indent=2), encoding="utf-8")

    con = source.connect(a.db)       # a clear error here if the file is missing
    try:
        # outputs built from another v4 file are invalid
        source_path = output / "source.json"
        trace = _fingerprint(Path(a.db))
        old = json.loads(source_path.read_text(encoding="utf-8")) if source_path.exists() else None
        if old != trace:
            _delete(path, timing, STEPS)
            source_path.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")

        chosen = list(a.step) if a.step else list(STEPS)
        forced = set(STEPS) if a.rebuild else set(a.step or ())
        ran: set[str] = set()
        for step in STEPS:
            if step not in chosen:
                continue
            upstream_ran = any(d in ran for d in DEPENDENCIES[step])
            if path[step].exists() and step not in forced and not upstream_ran:
                print(f"{step}: exists, skipped ({path[step]})", flush=True)
                continue
            for d in DEPENDENCIES[step]:
                if not path[d].exists():
                    raise FileNotFoundError(f"{path[d]} does not exist: first `--step {d}`")
            print(f"{step}: starting", flush=True)
            with _Meter() as m:
                if step == "daily":
                    info = {"row_count": write_daily(con, path["daily"], WINDOW)}
                elif step == "multipliers":
                    info = {"row_count": write_multipliers(con, path["daily"], path["multipliers"],
                                                           LEARN_END.date())}
                else:
                    info = write_lost_sales(con, step, path["daily"], path["multipliers"], path[step])
            gc.collect()
            ran.add(step)
            # dependants left out of the choice now rest on an old input
            _delete(path, timing, sorted(_dependants({step}) - set(chosen), key=STEPS.index))
            timing["steps"][step] = {"elapsed_s": round(m.seconds, 1),
                                     "peak_gb": round(m.peak / _GB, 2),
                                     "process_peak_gb": round(m.process_peak / _GB, 2), **info}
            write_timing()
            print(f"{step}: {m.seconds:.1f} s, peak {m.peak / _GB:.2f} GB, {info}", flush=True)
    finally:
        con.close()
    write_timing()
    return timing


if __name__ == "__main__":
    main()
