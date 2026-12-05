"""Alternative demand paths: the same world, a different flow of customers (spec §0/13, §4.4).

    ..\\..\\.venv\\Scripts\\python -m initial_allocation.paths        # 5 paths, in order; output/paths.json

The demand seed of path p is `game.demand_seed(p)` (path 0 the published world, p > 0
`DEMAND_SEED_BASE + p`): the Poisson and substitution draws of demand change, the product surprises
(λ), the world and the operations draws stay the same. Every path produces its own realised history
with Lumoda (`p<p>_lumoda`), learns the lookalike index and LightGBM again from the published form
of that history, takes the oracle's early primary demand from that path's `lumoda` hidden truth
(`game.Inputs`) and runs four arms: equal, lookalike, forecast (both uncapped: the same goods as
Lumoda, Ruling R44), oracle; t = 0 (`game.path_list`). Then three cluster arms
(`game.PATH_CLUSTER_ARMS`: cluster_ml, cluster_hidden; Store Clustering spec §4.4; cluster_k3,
Lumoda's groups, Ruling R23): the clusters (the K3 grid included) are rebuilt from that path's
`lumoda` tables with the clustering package's functions (`game.build_clusters`), the cluster share
from that path's learning table. The calibration (the cluster share's included) is path 0's (a
decision before the game, not chosen again per path). Path 0's runs have the same keys as the grid's
share block (from the cache; their measurements from `output/game.json`).

Output `output/paths.json`: per path the demand seed, a summary of the inputs (decision day,
learning rows, index / forecaster identity, the cluster arms' clustering identity and levels), the
runs' keys and metrics; "summary": per arm the min / median / max of the metrics over the paths and,
for pairs of arms, the "ahead on how many paths" counts (`COMPARISONS`; in the direction of
`HIGHER_IS_BETTER`). Unfinished work continues where it stopped (written after every run, the runs
cached); a path whose record was written with other code (`code_digest`) is measured again.

ORDER. The arms of the summary are listed in the Turkish edition's order (`ARM_ORDER`: the Turkish
short names sorted as text); nothing else here depends on how names sort.
"""

import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from initial_allocation import calibration, constants, engine, game, metrics

SUMMARY_METRICS = ("availability", "availability_first4", "lost_sales_rate", "season_end_leftover_pct",
                   "full_price_str", "markdown_try", "gross_profit_try", "share_wape", "rpt_units",
                   "replenishment_units", "broken_pair_share_pct", "sitting_cells", "fast_sellout_cells")
# (a, b): on how many paths a is ahead of b
COMPARISONS = (("equal", "lumoda"), ("lookalike", "lumoda"), ("forecast", "lumoda"), ("forecast", "lookalike"),
               ("oracle", "lumoda"), ("oracle", "forecast"), ("cluster_ml", "lumoda"), ("cluster_ml", "lookalike"),
               ("cluster_ml", "forecast"), ("cluster_hidden", "cluster_ml"), ("cluster_ml", "cluster_k3"),
               ("cluster_k3", "lumoda"))
HIGHER_IS_BETTER = {"availability": True, "season_end_leftover_pct": False, "lost_sales_rate": False,
                    "full_price_str": True, "gross_profit_try": True, "share_wape": False}
# The summary's arms in the Turkish edition's order: the Turkish short names sorted as text (benzer, esit,
# kahin, kume_gizli, kume_k3, kume_ml, lumoda, tahmin); an arm not listed comes after, by its text
ARM_ORDER = ("lookalike", "equal", "oracle", "cluster_hidden", "cluster_k3", "cluster_ml", "lumoda", "forecast")


def _arm_key(arm: str) -> tuple:
    return (ARM_ORDER.index(arm), arm) if arm in ARM_ORDER else (len(ARM_ORDER), arm)


def code_digest() -> str:
    """The code and data that fix a path's record: the run code digest, the v4 fingerprint, `metrics`,
    `game`, `calibration` and `paths` outside the run digest, and the clustering package (the cluster
    arms' clusters and share are built on a path with its functions; `store_clustering.game.code_digest`).
    Without the clustering package (not ported yet) its part is None: the record then changes when it
    is installed, and the paths are measured again."""
    excluded = {Path(m.__file__).name: hashlib.sha256(Path(m.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                for m in (metrics, game, calibration, sys.modules[__name__])}
    try:
        clustering = game._clustering().game.code_digest()
    except ImportError:
        clustering = None
    content = {"run": engine.code_digest(), "data": engine.data_fingerprint(), "excluded": excluded,
               "clustering": clustering}
    return hashlib.sha256(json.dumps(content, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def summarise(paths: dict) -> dict:
    """Per arm the min / median / max of the metrics over the paths; for pairs of arms on how many paths
    one is ahead."""
    arms = sorted({k for y in paths.values() for k in y.get("runs", {})}, key=_arm_key)
    s = {"arms": {}, "ahead": {}}
    for arm in arms:
        s["arms"][arm] = {}
        for m in SUMMARY_METRICS:
            v = np.array([y["runs"][arm]["metrics"][m] for y in paths.values()
                          if arm in y.get("runs", {})], dtype=float)
            if len(v):
                s["arms"][arm][m] = {"min": float(v.min()), "median": float(np.median(v)),
                                     "max": float(v.max()), "n": int(len(v))}
    for a, b in COMPARISONS:
        pairs = [(y["runs"][a]["metrics"], y["runs"][b]["metrics"]) for y in paths.values()
                 if a in y.get("runs", {}) and b in y.get("runs", {})]
        count = {"path": len(pairs)}
        for m, higher in HIGHER_IS_BETTER.items():
            count[m] = int(sum((x[m] > z[m]) if higher else (x[m] < z[m]) for x, z in pairs))
        s["ahead"][f"{a}|{b}"] = count
    return s


def run_path(path: int, cal: dict, setup: game.Setup, record: dict, write) -> dict:
    """A path's inputs and its eight runs (five arms + three cluster arms); `write()` after every run
    (the record grows in `record`)."""
    t0 = time.perf_counter()
    G = game.Inputs(path, setup, cal)
    game_records = game.read_json(setup.game_path).get("runs", {}) if int(path) == 0 else {}
    record.update({"path": int(path), "demand_seed": game.demand_seed(path)})
    runs = record.setdefault("runs", {})
    for short, s in game.path_list(path, cal):
        previous = runs.get(short) or game_records.get(s.name)
        k, e = game.run_one(s, G, cal, None, previous)
        del k
        runs[short] = {a: e[a] for a in ("key", "measure_code", "run_spec", "resolution", "signature", "demand_seed",
                                         "engine_seconds", "peak_memory_gb", "metrics") if a in e} | {"name": s.name}
        record["inputs"] = dict(G.info)
        if "index" in G.__dict__:
            record["inputs"]["index"] = G.index.identity
        if "forecaster" in G.__dict__:
            record["inputs"]["forecaster"] = G.forecaster.identity
        if s.arm == "cluster":
            runs[short]["cluster"] = {a: G.cluster_info(s.cluster)[a] for a in ("start", "min_count", "level", "index",
                                                                               "share", "pairs", "zero_share",
                                                                               "clustering")}
        write()
    record["total_seconds"] = round(time.perf_counter() - t0, 1)
    del G
    gc.collect()
    return record


def run(n: int = constants.PATH_COUNT, setup: game.Setup | None = None, cal: dict | None = None) -> dict:
    """`n` paths (0 … n−1), in order; writes `output/paths.json` after every run."""
    setup = setup or game.Setup()
    cal = cal if cal is not None else calibration.read()
    path_file = Path(setup.output) / "paths.json"
    record = game.read_json(path_file)
    record.update({"n": int(n), "base": constants.DEMAND_SEED_BASE, "arms": list(game.PATH_ARMS),
                   "cluster_arms": list(game.PATH_CLUSTER_ARMS)})
    paths = record.setdefault("paths", {})
    code = code_digest()
    for key in [k for k, v in paths.items() if v.get("code") != code]:
        print(f"path {key}: the record has other code or another v4 file; it will be measured again", flush=True)
        del paths[key]

    def write():
        record["summary"] = summarise({k: v for k, v in paths.items() if int(k) < n})
        game.write_json(path_file, record)

    for path in range(n):
        y = paths.get(str(path))
        if y is not None and y.get("done"):
            continue
        y = paths.setdefault(str(path), {"code": code})
        run_path(path, cal, setup, y, write)
        y["done"] = True
        write()
        print(f"path {path}: {y['total_seconds']:.0f} s", flush=True)
    write()
    return record


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    game.keep_awake()
    t0 = time.perf_counter()
    run()
    print(f"paths done: {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
