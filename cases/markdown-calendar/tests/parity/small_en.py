r"""The English side of the SMALL-world parity (`small_tr.py` is the Turkish side; its note lists the steps).

The same pipeline on the generator's SMALL world with this case's English code: the calibration, the grid, the
ablation block, the analysis, the story, the demo file and the report (`--small`, always a draft). Written to
OUT: the outputs (`output/`) and `small.json` (per run the digest of every log; per path and test season what
was learnt; the stage times and the peak memory). The run names, keys, labels and log columns are English; the
numbers, the option and store indexes of the logs, and so their digests must equal the Turkish file's
(`tests/test_parity.py`).

    ..\..\.venv\Scripts\python tests\parity\small_en.py output\parity\small_en
"""

import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]                        # analysis.py, report.py, scenarios.py


def array_digest(df) -> dict:
    """`small_tr.array_digest`, the same code: the rows, the columns and the SHA-256 of every column's values
    as float64 in column order (logs are numeric)."""
    h = hashlib.sha256()
    for c in df.columns:
        a = np.ascontiguousarray(df[c].to_numpy(dtype=np.float64))
        h.update(np.where(np.isnan(a), np.nan, a).tobytes())
    return {"rows": int(len(df)), "columns": int(len(df.columns)), "digest": h.hexdigest()}


def main(out: str) -> None:
    from initial_allocation import engine  # noqa: PLC0415
    from markdown_calendar import game, story  # noqa: PLC0415

    import analysis  # noqa: PLC0415
    import report  # noqa: PLC0415
    import scenarios  # noqa: PLC0415

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    setup = game.Setup(scale="small", cache=out / "runs", output=out / "output", learning=out / "learning",
                       progress=False)
    clock, t0 = {}, time.perf_counter()

    def stage(name):
        nonlocal t0
        t = time.perf_counter()
        clock[name] = round(t - t0, 1)
        t0 = t
        print(f"[{name}] {clock[name]} s, peak {engine._peak_memory_gb()} GB", flush=True)

    game.calibrate(setup)
    stage("calibration")
    game.run_all(game.ALL, setup)
    stage("grid")
    game.run_all("ablation", setup)
    stage("ablation")
    analysis.write(analysis.build(setup), setup.output / "analysis.json")
    stage("analysis")
    h = story.build(setup)
    story.target(setup).write_text(json.dumps(story._jsonable(h), ensure_ascii=False, indent=1) + "\n",
                                   encoding="utf-8", newline="\n")
    stage("story")
    record = json.loads(setup.game_path.read_text(encoding="utf-8"))
    demo = setup.output / f"{scenarios.SERIES}.json"
    scenarios.write(scenarios.build(record), demo)
    v = report.prepare(small=True, output=setup.output, demo_path=demo, cache=setup.cache)
    code, text = report.buffered(lambda: report.body(v))
    if code:
        raise SystemExit("the English SMALL report broke its conservation checks")
    (setup.output / "report.txt").write_text(text, encoding="utf-8")
    stage("report")

    runs = {}
    for name, e in sorted(record["runs"].items()):
        k = engine._read_lazy(engine._folder(setup.cache, name, e["key"]), e["key"])
        runs[name] = {hook: array_digest(df.reset_index(drop=True)) for hook, df in sorted(k.logs.items())}
    learnt = {}
    for p in (0, *game.PATHS):
        P = game.GamePath(p, setup)
        for s in ("AW24", "SS25"):
            lt = P.learnt(s)
            learnt[f"{p}|{s}"] = {
                "eps_promotion": lt.eps_promotion, "eps_markdown": lt.eps_markdown, "eps_plain": lt.eps_plain,
                "salvage": lt.salvage, "returns": lt.returns, "transaction_discount": lt.transaction_discount,
                "seasons": list(lt.seasons),
                "weekday": [[k[0], k[1], v] for k, v in lt.weekday.items()], "special_day": lt.special_day,
                "life_cycle": [list(r) for r in lt.life_cycle.itertuples(index=False, name=None)],
                "size_share": array_digest(lt.size_share[["share"]])}
        del P
    stage("digests")
    (out / "small.json").write_text(json.dumps({"runs": runs, "learnt": learnt, "seconds": clock,
                                                "peak_memory_gb": engine._peak_memory_gb()},
                                               ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    shutil.rmtree(out / "runs", ignore_errors=True)
    shutil.rmtree(out / "learning", ignore_errors=True)
    print(f"written: {out}")


if __name__ == "__main__":
    main(sys.argv[1])
