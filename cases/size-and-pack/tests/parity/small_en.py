r"""The English side of the SMALL-world parity (`small_tr.py` is the Turkish side).

The same work with this case's English code: the whole grid (`game.run_all("all")`) on the
generator's SMALL world, then every path's inputs (`game.PathInputs`) rebuilt from the run cache,
and the same comparable content under the same wrapper keys, in English. `compare.py` translates
the Turkish file through the glossary and compares the two exactly (`tests/test_parity.py`).

    ..\..\.venv\Scripts\python tests\parity\small_en.py output\parity\small_en.json

The run cache goes to `output/parity/en_tmp/`.
"""

import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CASE = HERE.parents[1]
TMP = CASE / "output" / "parity" / "en_tmp"


def plain(x):
    """A JSON value (numpy to Python; NaN to None)."""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return [plain(v) for v in x.tolist()]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if math.isnan(float(x)) else float(x)
    return x


def table(df: pd.DataFrame) -> dict:
    return {"index": [str(i) for i in df.index], "columns": [str(c) for c in df.columns],
            "values": plain(df.to_numpy(dtype=object).tolist())}


def series(s: pd.Series) -> list:
    return [[str(i), plain(v)] for i, v in s.items()]


def pairs(d: dict) -> list:
    return [[str(o), str(m), int(n)] for (o, m), n in d.items()]


def design(t) -> dict:
    return {"patterns": plain(t.patterns), "assignment": series(t.assignment), "total_mismatch": t.total_mismatch,
            "is_optimal": bool(t.is_optimal), "method": t.method, "dc_feasible": plain(t.dc_feasible),
            "dc_excess": None if t.dc_excess is None else plain(t.dc_excess)}


def curve(e) -> dict:
    return {"store": table(e.store), "profile": series(e.profile), "chain": plain(e.chain),
            "source": plain(e.source), "kappa": e.kappa, "n": series(e.n), "weight": series(e.weight),
            "corrected": table(e.corrected), "profile_curve": table(e.profile_curve),
            "new_assignment": plain(e.new_assignment), "new_choice": plain(e.new_choice),
            "kappa_table": None if e.kappa_table is None else table(e.kappa_table),
            "censoring": plain(e.censoring)}


def main(out: str) -> None:
    from size_and_pack import game as oyun, runner  # noqa: PLC0415

    shutil.rmtree(TMP, ignore_errors=True)
    t0 = time.perf_counter()
    setup = oyun.Setup(scale="small", cache=TMP / "runs", output=TMP / "output", progress=False)
    oyun.run_all("all", setup)
    grid = time.perf_counter() - t0
    paths = {}
    for p in (0, *oyun.PATHS):
        G = oyun.PathInputs(p, setup)
        arms = [k for k in G.arms if oyun.ARMS[k].K is not None]
        r = {"curve": curve(G.curve), "raw_curve": table(G.curve_table("raw")),
             "designs": {k: {"order": design(G.design(k)), "dc": design(G.design(k, "dc"))} for k in arms},
             "same_arm": {k: oyun.same_arm(G, k) for k in arms},
             "definitions": oyun.dc_definitions_agree(G),
             "ns": {str(a): pairs(G.ns(a)) for a in (7, 12, 14)},
             "weight": {str(a): series(G.weight(a)) for a in (7, 12, 14)},
             "dc": table(G.dc), "order_dc": table(G.order_dc),
             "dc_share": {f"{a}_{d}": plain(G.dc_share(a, d)) for a in (7, 12, 14) for d in ("order", "dc")},
             "shipped_units": pairs(G.shipped_units), "five_size_options": list(G.five_size_options),
             "initial_allocation_table": table(runner.initial_allocation_table(G.lumoda)),
             "curve_diagnosis": G.curve_diagnosis()}
        if p == 0:
            r["k_curve"] = G.k_curve()
            r["oracle"] = G.oracle("p2")
        paths[str(p)] = plain(r)
        print(f"path {p}", flush=True)
    game = json.loads(setup.game_path.read_text(encoding="utf-8"))
    from initial_allocation import engine  # noqa: PLC0415
    content = {"game": game, "paths": paths,
               "seconds": {"grid": round(grid, 1), "total": round(time.perf_counter() - t0, 1)},
               "peak_memory_gb": engine._peak_memory_gb()}
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"written: {path} ({content['seconds']}, peak {content['peak_memory_gb']} GB)")


if __name__ == "__main__":
    main(sys.argv[1])
