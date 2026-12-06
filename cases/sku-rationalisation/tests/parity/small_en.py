r"""The English side of the SMALL-world parity (`small_tr.py` is the Turkish side; its note lists the steps).

The same pipeline on the generator's SMALL world with this case's English code: the grid (blocks `path0`,
`paths`, `depth`: 65 runs), the measurement, the analysis, the story, the demo file and the report (`--small`,
always a draft). Written to OUT: the outputs (`output/`) and `small.json` (per run the digest of every decision
log, of every numeric column of every table and of the hidden truth, its row counts and truth totals; the stage
times and the peak memory). The run names, keys, labels and columns are English; the numbers, and so their
digests, must equal the Turkish file's (`tests/test_parity.py`).

The SMALL world holds no scene (no game season has candidates in both directions; the Turkish story raises
`ValueError` there too): then `story.json` and the demo file are not written, and `story_parts.json` keeps the
story code's numbers all the same (`story_parts`, the same steps as `small_tr.story_parts`).

    ..\..\.venv\Scripts\python tests\parity\small_en.py output\parity\small_en
"""

import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]                        # analysis.py, report.py, scenarios.py


def array_digest(df) -> dict:
    """`small_tr.array_digest`, the same code: the rows, the numeric columns (int, float, bool; datetimes as
    int64 nanoseconds) in column order and the SHA-256 of their values as float64 (NaN normalised)."""
    h = hashlib.sha256()
    n = 0
    for c in df.columns:
        s = df[c]
        if isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object or pd.api.types.is_string_dtype(s.dtype):
            continue
        if pd.api.types.is_datetime64_any_dtype(s.dtype):
            a = s.to_numpy(dtype="datetime64[ns]").astype(np.int64).astype(np.float64)
        else:
            a = np.ascontiguousarray(s.to_numpy(dtype=np.float64, na_value=np.nan))
        h.update(np.where(np.isnan(a), np.nan, a).tobytes())
        n += 1
    return {"rows": int(len(df)), "numeric_columns": n, "digest": h.hexdigest()}


def write_json(path: Path, x) -> None:
    """JSON with numpy scalars as Python numbers (`small_tr.write_json`, the same code)."""
    path.write_text(json.dumps(x, ensure_ascii=False, indent=1, default=lambda v: v.item()), encoding="utf-8")


def story_parts(story, k) -> dict:
    """The story's measurement without the scene (`story_parts.json`; `small_tr.story_parts`): per game season the
    rule's option table, the Collection base, the pool and the candidates; the demo measurement of the subcategory
    of the first option the rule cut (the first season with a cut)."""
    from sku_rationalisation import constants  # noqa: PLC0415

    o = story._Measure(k)
    parts, first = {}, None
    for z in constants.GAME_SEASONS:
        t, b = o.ot(z), o.base(z)
        m = b["median_ratio"]
        parts[z] = {"table": t.to_dict("records"), "base": b, "pool": story.pool(t, m),
                    "candidates": story.candidates(t, median=m).to_dict("records")}
        if first is None and len(t):
            first = str(t["subcategory"].iloc[0])
    parts["demo"] = {"subcategory": first,
                     "seasons": {z: story.demo_measure(o, first, z) for z in constants.GAME_SEASONS}}
    return parts


def main(out: str) -> None:
    from initial_allocation import engine  # noqa: PLC0415
    from sku_rationalisation import game, ordering, story  # noqa: PLC0415

    import analysis  # noqa: PLC0415
    import report  # noqa: PLC0415
    import scenarios  # noqa: PLC0415

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    setup = game.Setup(scale="small", cache=out / "runs", output=out / "output")
    clock, t0 = {}, time.perf_counter()

    def stage(name):
        nonlocal t0
        t = time.perf_counter()
        clock[name] = round(t - t0, 1)
        t0 = t
        print(f"[{name}] {clock[name]} s, peak {engine._peak_memory_gb()} GB", flush=True)

    game.run_grid(game.BLOCKS, setup)
    stage("grid")
    game.measure(setup)
    stage("measure")
    analysis.write(analysis.measure(setup), setup.output / "analysis.json")
    stage("analysis")
    k = story.Source(output=setup.output, cache=setup.cache)
    try:
        story.write(k)
        story_error = None
    except ValueError as e:              # the SMALL world may have no scene (no season with both directions)
        story_error = str(e)
    write_json(setup.output / "story_parts.json", story_parts(story, k))
    stage("story")
    if story_error is None:
        h = scenarios.read_story(setup.output / "story.json")
        scenarios.write(scenarios.build(h), setup.output / f"{scenarios.SERIES}.json")
    v = report.prepare(small=True, output=setup.output, cache=setup.cache)
    code, text = report.buffered(lambda: report.body(v))
    if code:
        raise SystemExit("the English SMALL report broke its conservation checks")
    (setup.output / "report.txt").write_text(text, encoding="utf-8")
    stage("report")

    record = json.loads(setup.game_path.read_text(encoding="utf-8"))
    runs, seen = {}, set()
    for name in ordering.sort_values(record["runs"], "run"):
        e = record["runs"][name]
        folder = None
        for d in setup.cache.glob(f"*_{e['key'][:20]}"):
            folder = d
        if folder is None or folder.name in seen:
            continue
        seen.add(folder.name)
        r = engine._read_lazy(folder, e["key"])
        runs[folder.name.rsplit("_", 1)[0]] = {
            "logs": {hook: array_digest(df.reset_index(drop=True)) for hook, df in sorted(r.logs.items())},
            "tables": {t: array_digest(r.table(t)) for t in sorted(r.meta["tables"])},
            "truth": array_digest(r.table(engine.TRUTH)),
            "row_counts": r.meta["row_counts"], "truth_totals": r.meta["truth_totals"]}
    stage("digests")
    (out / "small.json").write_text(json.dumps({"runs": runs, "seconds": clock, "story_error": story_error,
                                                "peak_memory_gb": engine._peak_memory_gb()},
                                               ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    shutil.rmtree(out / "runs", ignore_errors=True)
    shutil.rmtree(setup.published, ignore_errors=True)
    print(f"written: {out}")


if __name__ == "__main__":
    main(sys.argv[1])
