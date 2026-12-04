r"""The English side of the SMALL-world parity (`small_tr.py` is the Turkish side).

Both editions run the same slice of the case on the generator's SMALL world (21 stores,
1,553 SKUs, the full calendar up to 2026-01-01; the game window AW25's 18 Mondays as in the
FULL run), each in its own temporary run cache, and write what they produced;
`tests/test_parity.py::test_small_world_*` compares the two through the glossary.

The slice, in the order of the real pipeline (README "Running"):

    preparation   path 0's `lumoda_unconstrained` run (Lumoda + recorders), the path's own
                  DuckDB (`build_database`: the published form), LightGBM with the real
                  parameters (`forecast.PARAMETERS`), the daily table and `rule_simple`'s
                  multipliers
    calibration   the reference cap from that DuckDB and `calibration.calibrate` (18 runs in
                  the AW24 window; the runs end on `CAL_LAST`)
    grid          the equivalence block, the 9 rule arms of the demo block (3 buy levels ×
                  3 caps), the whole sweep block (20 runs: families, horizon, pack rules,
                  priorities at two buy levels, caps, Lumoda constrained, rule_simple,
                  forecast_floor, forecast) and the scarcity decision; `output/game.json`
    paths         `paths.run(n=2)`: path 0 from the grid, path 1 (its own Lumoda run,
                  DuckDB, LightGBM and four arms); `output/paths.json`
    equality      offline ↔ view LightGBM features (`output/equality.json`)
    story         `write_story_input` and `story.main` (the ladder's first place, then forced
                  to it: the default executor choice is a FULL-world SKU)
    report        `report_b.prepare` (the engine does not run; the demo dial's 18 forecast runs
                  are not in the slice, so `scenarios.build` is left out) and every section of
                  `report.py` one by one: its text, or the error it stopped with, and the
                  conservation checks it added

Written to OUT: the case's `output/` (JSON, story input, forecasters, the daily table) and
`small.json`: per run the digest of every log and of the shipment table (`frame_digest`), the
report sections, the stage times and the peak memory.

    set PYTHONIOENCODING=utf-8
    ..\..\.venv\Scripts\python tests\parity\small_en.py output\parity\small_en

~20 min, peak ~1.4 GB (53 SMALL engine runs of ~15–25 s, two LightGBM trainings). The run cache stays in OUT/runs: a
second call reuses every run whose key still holds (a changed module runs again).
"""

import contextlib
import functools
import hashlib
import io
import json
import sys
import time
import traceback
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

CASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CASE))                     # report.py, report_b.py, scenarios.py

CAL_LAST = date(2025, 1, 6)                       # the calibration runs' last day (the AW24 window ends 2024-12-31)
SCALE = "small"


def frame_digest(df: pd.DataFrame) -> dict:
    """A frame's rows, columns and content as one SHA-256: numbers as int64 / float64 bytes,
    dates as int64 nanoseconds, every string column as the codes of its values in the order
    they first appear (`uniques`, so the other edition's values can be translated and the
    codes compared)."""
    h = hashlib.sha256()
    uniques, kinds = {}, []
    for c in df.columns:
        s = df[c]
        if isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object or pd.api.types.is_string_dtype(s.dtype):
            codes, u = pd.factorize(s.astype(object), sort=False, use_na_sentinel=True)
            a, kind = codes.astype(np.int64), "s"
            uniques[c] = [str(x) for x in u]
        elif pd.api.types.is_datetime64_any_dtype(s.dtype):
            a, kind = s.to_numpy("datetime64[ns]").view(np.int64), "M"
        elif pd.api.types.is_bool_dtype(s.dtype):
            a, kind = s.to_numpy().astype(np.int64), "b"
        elif pd.api.types.is_integer_dtype(s.dtype):
            a, kind = s.to_numpy().astype(np.int64), "i"
        else:
            a, kind = s.to_numpy(dtype=np.float64), "f"
            a = np.where(np.isnan(a), np.nan, a)          # one NaN bit pattern
        kinds.append(kind)
        h.update(kind.encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return {"rows": int(len(df)), "columns": [str(c) for c in df.columns], "kinds": kinds, "uniques": uniques,
            "digest": h.hexdigest()}


def run_digests(k) -> dict:
    """Every log of a run and its shipment table (the decisions the engine applied)."""
    out = {f"log:{name}": frame_digest(df.reset_index(drop=True)) for name, df in sorted(k.logs.items())}
    out["table:shipment"] = frame_digest(k.table("shipment"))
    return out


class Clock:
    def __init__(self):
        self.t0 = time.perf_counter()
        self.stages = {}

    def __call__(self, stage: str) -> None:
        t = time.perf_counter()
        self.stages[stage] = round(t - self.t0, 1)
        self.t0 = t
        print(f"[{stage}] {self.stages[stage]} s", flush=True)


def main(work: str) -> None:
    import report
    import report_b
    import scenarios

    from warehouse_to_store import calibration, engine, game, paths, source, story

    work = Path(work)
    out = work / "output"
    (work / "done.json").unlink(missing_ok=True)
    clock = Clock()
    setup = game.Setup(scale=SCALE, cache=work / "runs", output=out, progress=False)
    w = engine.world(SCALE)
    day0 = pd.Timestamp(w.calendar["date"].iloc[0])

    # 1. Preparation
    H = game.preparation(0, setup)
    H.multipliers()
    clock("preparation")

    # 2. Calibration
    con = game.connect(H.db, setup)
    try:
        cap = calibration.reference_cap(con)
    finally:
        con.close()
    run_fn = game.calibration_runner(scale=SCALE, cache=setup.cache,
                                     n_days=int((pd.Timestamp(CAL_LAST) - day0).days) + 1, progress=None)
    cal = calibration.calibrate(run_fn, cap)
    calibration.write(cal, out / "calibration.json")
    clock("calibration")

    # 3. Grid: equivalence, the demo block's rule arms, the sweep, the scarcity decision
    game.run_all("equivalence", setup, cal, keep=False)
    game_path = out / "game.json"
    record = game._json_read(game_path)
    state = {"buy_level": 1.0}
    for s in game._order([s for s in game.GRID["demo"] if s.arm == "rule"]):
        if s.buy_level != state["buy_level"]:
            engine.world.cache_clear()
            state["buy_level"] = s.buy_level
        k, e = game.run_one(s, H, cal, setup, record["runs"].get(s.name))
        record["runs"][s.name] = {"group": "demo", **e}
        game._json_write(game_path, record)
        del k
    engine.world.cache_clear()
    game.run_all("sweep", setup, cal, keep=False)
    record = game._json_read(game_path)
    record["scarcity"] = game.scarcity_decision(record["runs"])
    game._json_write(game_path, record)
    clock("grid")

    # 4. Paths 0 and 1
    paths.run(2, setup, cal)
    clock("paths")

    # 5. Equality check
    game.equality_check(setup, H=game.preparation(0, setup))
    clock("equality")

    # 6. Story: input, then the scene (the ladder's first place, forced to it)
    game.write_story_input(setup, cal)
    choose = story.choose_from_features

    def ladder_first(f, force=None):
        first = choose(f, None)["first"]
        return choose(f, (str(first["option_id"]), str(first["product_id"])))

    story.choose_from_features = ladder_first
    with contextlib.redirect_stdout(io.StringIO()):
        story.main(["--input", str(out / "story_input"), "--game", str(game_path), "--db", str(H.db),
                    "--output", str(out / "story.json")])
    story.choose_from_features = choose
    clock("story")

    # 7. Report: report_b.prepare on the SMALL world, then every section
    connect = source.connect
    source.connect = lambda path=None: connect(path or H.db)
    report_b.build_axis = lambda: _axis(report_b, engine, source)
    report_b.Cache = functools.partial(report_b.Cache, folder=setup.cache)

    build = scenarios.build
    scenarios.build = lambda *_, **__: None       # the demo dial: its 18 forecast runs are not in the slice
    try:
        v = report_b.prepare(out)
    finally:
        scenarios.build = build
    sections, checks = [], []
    for name, f in report.SECTIONS:
        buffer, n0 = io.StringIO(), len(checks)
        try:
            with contextlib.redirect_stdout(buffer):
                f(v, checks)
            error = None
        except Exception as e:  # noqa: BLE001 — a section the slice cannot feed is recorded, not fatal
            error = f"{type(e).__name__}: {e}"
            if not isinstance(e, (KeyError, AttributeError, TypeError, AssertionError, RuntimeError)):
                error += "\n" + traceback.format_exc(limit=3)
        sections.append({"name": name, "error": error, "text": buffer.getvalue(),
                         "checks": [bool(ok) for _, ok in checks[n0:]]})
    clock("report")

    # 8. Digests of every run's logs and shipments
    runs = {}
    cache = report_b.Cache(record["runs"])
    for name in record["runs"]:
        runs[name] = run_digests(cache.open(name))
    p = game._json_read(out / "paths.json")
    for path, y in p["paths"].items():
        if int(path) == 0:
            continue
        c = report_b.Cache({f"p{path}_{a}": {"key": e["key"]} for a, e in y["runs"].items()})
        for a in y["runs"]:
            runs[f"p{path}_{a}"] = run_digests(c.open(f"p{path}_{a}"))
    clock("digests")

    result = {"runs": runs, "report": sections, "stages": clock.stages,
              "peak_memory_gb": engine._peak_memory_gb()}
    (work / "small.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    (work / "done.json").write_text(json.dumps({"stages": clock.stages}), encoding="utf-8")
    print(f"written: {work / 'small.json'}  ({sum(clock.stages.values()):.0f} s, peak "
          f"{result['peak_memory_gb']} GB)", flush=True)


def _axis(report_b, engine, source):
    """`report_b.build_axis` on the SMALL world."""
    w = engine.world(SCALE, 1.0)
    return report_b.Axis(w=w, h=source.build_cell_map(w), idx=report_b._CellIndex(source.cell_key(w)),
                         day0=report_b._ts(w.calendar["date"].iloc[0]))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main(sys.argv[1])
