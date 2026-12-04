"""The case's preparation: `python -m repeat_order.prepare`.

One step, one file:

    daily    output/daily.parquet    2023-01-01 .. 2025-12-31 store + online daily
                                     table (`retail_analytics.prepare.write_daily`;
                                     day_state: in_stock / sold_out / out_of_stock).
                                     The same definition as the lost-sales and
                                     block-transfer cases. ~6–10 min, once.

Every later task (curve, decision-time layers, candidate labels, calibration) reads
this file. Readers:

    daily_path(output, con)     the file's path; a RuntimeError naming the command to
                                run if it is missing or was built from another v4 file
    pool_daily(path, con, pool, t)
                                the rows of the decision pool
                                (`censoring.decision_demand`), only `date < t`, with
                                Simple's feature columns (`features.add`, from the
                                published tables)
    multipliers(con, path, t)   the decision-time multipliers
                                (`prepare.multipliers_closed`), cached on disk per
                                set of closed seasons

Cache: `source.json` records which v4 file, which window and which code the output
was built from (the absolute path, size and mtime of the v4 file; `code_digest`: this
file + the closure of the shared modules it imports) and a digest of the table's
content (`daily_sha256`). When one changes, the multiplier files are deleted and the
daily table is rebuilt; if the new table is byte for byte the old one, the old file
(and its mtime) is kept: the same content does not needlessly invalidate the cache of
the learning that reads it (`game._learning_key` looks at the file's mtime). The
multiplier file's name carries the set of closed seasons
(`multipliers_SS23-AW23.pkl`): the multipliers change only with that set
(`prepare.multipliers_closed`), so a file built at a later decision date does not mix
into an earlier date's set.

This module does not enter a policy (it is in the engine's `RUN_EXCLUDED`): whatever is
learnt from its table (curve, model) reaches a policy through its `parameters`. It
does not touch the hidden truth (`referee`, `perakende_veri`, `repeat_order.engine`).
"""

import argparse
import ast
import hashlib
import json
import pickle
import time
from datetime import date
from pathlib import Path

import pandas as pd
from retail_analytics import features
from retail_analytics import prepare as shared_prepare
from retail_analytics import source as shared

WINDOW = (date(2023, 1, 1), date(2025, 12, 31))     # as in lost sales and block transfer
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "output"
DAILY = "daily.parquet"
SOURCE = "source.json"
COMMAND = "cd cases/rpt && ..\\..\\.venv\\Scripts\\python -m repeat_order.prepare"

# The feature columns Simple reads (the same list as the shared library's)
SIMPLE_FEATURES = list(shared_prepare.ESTIMATOR_FEATURES["simple"])
DAILY_COLUMNS = list(shared_prepare.DAILY_COLUMNS)


SHARED_PACKAGE = "retail_analytics"
SHARED_ROOT = Path(shared_prepare.__file__).resolve().parent


# Code digest. The same as `engine.shared_closure` (AST); this module cannot import
# `repeat_order.engine` (the engine opens the generator), a new module of the package
# cannot exist without entering one of the engine's two lists (RUN_MODULES /
# RUN_EXCLUDED), and changing engine.py changes every run key. Equality tested
# (`test_code_closure_equals_the_engines`).

def _imports(path: Path, package: str) -> set[str]:
    tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for d in ast.walk(tree):
        if isinstance(d, ast.Import):
            names |= {a.name for a in d.names}
        elif isinstance(d, ast.ImportFrom):
            base = ".".join([package] + ([d.module] if d.module else [])) if d.level else (d.module or "")
            names.add(base)
            names |= {f"{base}.{a.name}" for a in d.names}
    return names


def _shared_names(names: set[str], root: Path) -> set[str]:
    prefix = SHARED_PACKAGE + "."
    return {a[len(prefix):].split(".")[0] for a in names if a.startswith(prefix)} & {
        p.stem for p in root.glob("*.py")}


def shared_closure(file: Path = Path(__file__), root: Path = SHARED_ROOT) -> list[str]:
    """The shared modules `file` imports and the closure of their imports inside the
    shared package (sorted)."""
    todo = _shared_names(_imports(file, "repeat_order"), root)
    seen: set[str] = set()
    while todo:
        m = todo.pop()
        seen.add(m)
        todo |= _shared_names(_imports(root / f"{m}.py", SHARED_PACKAGE), root) - seen
    return sorted(seen)


def code_files() -> dict[str, Path]:
    """The code that builds the daily table and the multipliers: this file + its shared
    closure."""
    d = {"repeat_order/prepare.py": Path(__file__).resolve()}
    d |= {f"shared/{m}.py": SHARED_ROOT / f"{m}.py" for m in shared_closure()}
    return d


def code_digest() -> str:
    """sha256 of the relative path + content of `code_files` (line ends LF)."""
    digest = hashlib.sha256()
    for name, path in sorted(code_files().items()):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(Path(path).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def content_digest(path: Path) -> str:
    """The file's byte sha256 (the daily table's content fingerprint)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _fingerprint(db: Path) -> dict:
    info = Path(db).stat()
    return {"path": str(Path(db).resolve()), "size": info.st_size, "mtime_ns": info.st_mtime_ns}


def _trace(db: Path) -> dict:
    """The inputs that fix the daily table: v4 file, window, code."""
    return {"db": _fingerprint(db), "window": _window_trace(), "code": code_digest()}


def _connection_file(con) -> Path | None:
    rows = con.execute(
        "select path from duckdb_databases() where not internal and path is not null").fetchall()
    return Path(rows[0][0]) if rows else None


def daily_path(output: Path = DEFAULT_OUTPUT, con=None) -> Path:
    """The path of `daily.parquet`. A `RuntimeError` if the file or `source.json` is
    missing, if it was built with another window or another code (`code_digest`), or
    if `con`'s file differs from the recorded one (path, size, mtime)."""
    output = Path(output)
    path, trace_path = output / DAILY, output / SOURCE
    if not path.exists() or not trace_path.exists():
        raise RuntimeError(f"{path} does not exist. Run first: {COMMAND}")
    recorded = json.loads(trace_path.read_text(encoding="utf-8"))
    if recorded.get("window") != _window_trace():
        raise RuntimeError(f"{path} was built with another window. Run: {COMMAND} --rebuild")
    if recorded.get("code") != code_digest():
        raise RuntimeError(f"{path} was built with other code (prepare + shared closure). Run: {COMMAND}")
    db = _connection_file(con) if con is not None else None
    if db is not None and recorded.get("db") != _fingerprint(db):
        raise RuntimeError(f"{path} was built from another v4 file ({recorded.get('db')}); "
                           f"now {db}. Run: {COMMAND}")
    return path


def _window_trace() -> list[str]:
    return [WINDOW[0].isoformat(), WINDOW[1].isoformat()]


def pool_daily(path: Path, con, pool: pd.DataFrame, t) -> pd.DataFrame:
    """The daily rows of the decision pool: the options in `pool.option_id`,
    `min(pool.start) <= date < t`, with Simple's feature columns.

    Cutting the window per option (`start`, `end`) is `censoring.decision_demand`'s
    job; here only the rows to read are narrowed (memory). `t` excluded: the decision
    date and later are not even read."""
    t = pd.Timestamp(t).normalize()
    options_ = sorted(map(str, pd.unique(pool["option_id"])))
    start = pd.Timestamp(pd.to_datetime(pool["start"]).min())
    filters = [("option_id", "in", options_), ("date", ">=", start), ("date", "<", t)]
    df = pd.read_parquet(path, columns=DAILY_COLUMNS, filters=filters).reset_index(drop=True)
    return features.add(con, df, SIMPLE_FEATURES)


def multipliers(con, path: Path, t, output: Path | None = None):
    """Decision-time multipliers (`prepare.multipliers_closed(con, path, t)`).

    With `output` (default: the daily file's folder) they are kept as
    `multipliers_<set>.pkl` per set of closed seasons and reused; `main` deletes
    these files when the daily file is rebuilt."""
    path = Path(path)
    output = path.parent if output is None else Path(output)
    closed = shared_prepare.closed_seasons(con, path, pd.Timestamp(t).date())["season_code"].tolist()
    if not closed:
        raise ValueError(f"multipliers: no season closed on {pd.Timestamp(t).date()}")
    file = output / f"multipliers_{'-'.join(closed)}.pkl"
    if file.exists() and file.stat().st_mtime_ns >= path.stat().st_mtime_ns:
        with open(file, "rb") as f:
            return pickle.load(f)
    c = shared_prepare.multipliers_closed(con, path, pd.Timestamp(t).date())
    temp = file.with_suffix(".pkl.writing")
    with open(temp, "wb") as f:
        pickle.dump(c, f)
    temp.replace(file)
    return c


def multiplier_finder(con, path: Path, output: Path | None = None):
    """`t → multipliers(con, path, t)` (cached in the process); with no season closed at
    `t` (the decisions of SS23, the window's first season: AW22 enters the window cut
    in half) the neutral `Multipliers()` — no multiplier is known then. The candidate
    rows and the calibration call this at every decision date."""
    from retail_analytics.multipliers import Multipliers

    memo: dict = {}

    def find(t):
        closed = tuple(shared_prepare.closed_seasons(con, Path(path), pd.Timestamp(t).date())["season_code"])
        if closed not in memo:
            memo[closed] = multipliers(con, path, t, output) if closed else Multipliers()
        return memo[closed]

    return find


def _parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m repeat_order.prepare", description=__doc__.split("\n")[0])
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--db", type=Path, default=shared.DEFAULT_PATH)
    p.add_argument("--rebuild", action="store_true", help="rebuild an existing daily table")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    a = _parse(argv)
    output: Path = a.output
    output.mkdir(parents=True, exist_ok=True)
    path, trace_path = output / DAILY, output / SOURCE
    trace = _trace(a.db)
    old = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.exists() else None
    old_inputs = None if old is None else {k: old.get(k) for k in trace}
    old_digest = None
    if old_inputs != trace or a.rebuild:
        for file in output.glob("multipliers_*.pkl"):
            print(f"deleting: {file}", flush=True)
            file.unlink()
        trace_path.unlink(missing_ok=True)
        if path.exists():
            # The new table is built beside it; if the content is the same the old file
            # is kept (see the module note)
            old_digest = content_digest(path)
    result = {}
    if path.exists() and old_digest is None:
        print(f"daily: exists, skipped ({path})", flush=True)
        return result
    target = path if old_digest is None else output / ("new_" + DAILY)
    con = shared.connect(a.db)
    try:
        print("daily: starting", flush=True)
        t0 = time.perf_counter()
        n = shared_prepare.write_daily(con, target, WINDOW)
        result = {"rows": n, "build_seconds": round(time.perf_counter() - t0, 1)}
    finally:
        con.close()
    digest = content_digest(target)
    if target != path:
        if digest == old_digest:
            print("daily: the new table is byte for byte the old one; old file kept", flush=True)
            target.unlink()
        else:
            print("daily: content changed; old file replaced by the new one", flush=True)
            target.replace(path)
        result["same_content"] = digest == old_digest
    trace_path.write_text(json.dumps(trace | {"daily_sha256": digest}, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    (output / "prepare_time.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"daily: {result}", flush=True)
    return result


if __name__ == "__main__":
    main()
