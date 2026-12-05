r"""The English side of the SMALL-world parity (`small_tr.py` is the Turkish side; its note lists the steps).

The same pipeline on the generator's SMALL world with this case's English code: the control arm's
calibration, the accuracy grid, the money grid, the analysis, the scene, the report (`--small`, always a
draft) and the demo file read from it. Written to OUT: the outputs (`output/`: game record, calibration,
analysis, scene, report, curve cache, referee cache) and `small.json` (curves in full, trend-table digests,
per money run the digest of every log, the report's checks, the demo, the stage times and the peak memory).
The names, keys, labels and column names are English; the numbers must equal the Turkish file's through the
glossary (`tests/test_parity.py`).

    cd C:\Claude\retailanalyticslab\cases\life-cycle-curve
    set PYTHONIOENCODING=utf-8
    ..\..\.venv\Scripts\python tests\parity\small_en.py output\parity\small_en
"""

import contextlib
import hashlib
import io
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]                        # analysis.py, report.py, scenarios.py

_CURVE_FILE = re.compile(r"^(?P<arm>.+)_(?P<season>AW24|SS25)_p(?P<path>\d)_[0-9a-f]{16}\.parquet$")


def array_digest(df) -> dict:
    """`small_tr.array_digest`, the same code: the rows, the columns and the SHA-256 of every column's values
    as float64 in column order (logs are numeric)."""
    h = hashlib.sha256()
    for c in df.columns:
        a = np.ascontiguousarray(df[c].to_numpy(dtype=np.float64))
        h.update(np.where(np.isnan(a), np.nan, a).tobytes())
    return {"rows": int(len(df)), "columns": int(len(df.columns)), "digest": h.hexdigest()}


def column_digests(df: pd.DataFrame) -> dict:
    """`small_tr.column_digests`, the same code: per column its kind and digest. Numeric: the SHA-256 of the
    float64 values. Text: the distinct values in order of first appearance and the SHA-256 of the codes."""
    out = {}
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            a = np.ascontiguousarray(s.to_numpy(dtype=np.float64))
            out[str(c)] = {"kind": "number",
                           "digest": hashlib.sha256(np.where(np.isnan(a), np.nan, a).tobytes()).hexdigest()}
        else:
            codes, uniques = pd.factorize(s.astype(str), sort=False)
            out[str(c)] = {"kind": "text", "values": [str(u) for u in uniques],
                           "digest": hashlib.sha256(np.ascontiguousarray(codes.astype(np.int64)).tobytes())
                           .hexdigest()}
    return {"rows": int(len(df)), "columns": out}


def _plain(v):
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, pd.Timestamp):
        return str(v)
    return v


def curve_tables(folder: Path) -> dict:
    """Every cached curve table in full: {"arm|season|path": {"columns", "rows"}}."""
    out = {}
    for f in sorted(Path(folder).glob("*.parquet")):
        m = _CURVE_FILE.match(f.name)
        if not m:
            continue
        t = pd.read_parquet(f)
        out[f"{m['arm']}|{m['season']}|{m['path']}"] = {
            "columns": [str(c) for c in t.columns],
            "rows": [[_plain(x) for x in r] for r in t.itertuples(index=False, name=None)]}
    return out


def main(out: str) -> None:
    from initial_allocation import engine  # noqa: PLC0415
    from markdown_calendar import game as md_game  # noqa: PLC0415

    import analysis  # noqa: PLC0415
    import report  # noqa: PLC0415
    import scenarios  # noqa: PLC0415
    from life_cycle_curve import constants, game, referee, story  # noqa: PLC0415

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    setup = md_game.Setup(scale="small", cache=out / "runs", output=out / "output", learning=out / "learning",
                          progress=False)
    clock, t0 = {}, time.perf_counter()

    def stage(name):
        nonlocal t0
        t = time.perf_counter()
        clock[name] = round(t - t0, 1)
        t0 = t
        print(f"[{name}] {clock[name]} s, peak {engine._peak_memory_gb()} GB", flush=True)

    game.ensure_calibration(setup)
    stage("calibration")
    game.accuracy_grid(setup=setup)
    stage("accuracy")
    game.money_grid(setup=setup)
    stage("money")
    analysis.write(0, setup=setup)
    stage("analysis")
    story.write(setup=setup)
    stage("story")

    # The same lenient wrapper as the Turkish side (`small_tr.py`): the SMALL world legitimately breaks some
    # checks that hold in the full world; the count is taken with every check passed, the outcomes kept below.
    real_check = report.conservation
    report.conservation = lambda checks, floor=True: real_check([(t, m, True, c) for t, m, _ok, c in checks],
                                                                floor=False)
    v = report.prepare(setup, draft=True)
    code, text = report.buffered(lambda: report.body(v))
    if code:
        raise SystemExit("the English SMALL report did not print")
    (Path(setup.output) / report.DRAFT_NAME).write_text(text, encoding="utf-8")
    checks: list = []
    for _name, section in report.SECTIONS:       # the same sections again, collecting the checks
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                section(v, checks)
            except report.Missing as e:
                checks.append((f"<missing {_name}>", "; ".join(e.items), False, ""))
    try:
        demo = scenarios.build(text)
    except Exception as e:  # noqa: BLE001 — recorded, compared with the Turkish error's presence
        demo = {"error": f"{type(e).__name__}: {e}"}
    stage("report")

    record = json.loads(setup.game_path.read_text(encoding="utf-8"))
    runs = {}
    for name, e in sorted((record.get("runs") or {}).items()):
        k = engine._read_lazy(engine._folder(setup.cache, name, e["key"]), e["key"])
        runs[name] = {hook: array_digest(df.reset_index(drop=True)) for hook, df in sorted(k.logs.items())}
    trends = {s: column_digests(referee.trend(0, s, setup).table) for s in constants.TEST_SEASONS}
    curves = curve_tables(Path(setup.output) / "curves")
    stage("digests")
    (out / "small.json").write_text(json.dumps(
        {"curves": curves, "trends": trends, "runs": runs,
         "checks": [[kind, bool(ok)] for kind, _text, ok, _class in checks],
         "demo": demo, "seconds": clock, "peak_memory_gb": engine._peak_memory_gb()},
        ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    shutil.rmtree(out / "runs", ignore_errors=True)
    shutil.rmtree(out / "learning", ignore_errors=True)
    print(f"written: {out}")


if __name__ == "__main__":
    main(sys.argv[1])
