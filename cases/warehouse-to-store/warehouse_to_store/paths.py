"""Alternative demand paths: the same world, a different customer stream (spec §4.5,
Ruling R28).

    ..\\..\\.venv\\Scripts\\python -m warehouse_to_store.paths        # 5 paths, in sequence; output/paths.json

Path p's demand seed is `game.demand_seed(p)` (path 0 the published world, p > 0
`DEMAND_SEED_BASE + p`); the world and the operations draws are the same on every path,
only the customer stream changes. Each path produces its own realised history with Lumoda
(`lumoda_unconstrained`, the learning history), trains LightGBM again on the published
form of that history (`game.preparation`: the path's DuckDB, `forecast.train_offline`) and
runs four arms at the reference point: lumoda (constrained), rule, forecast_floor, forecast
(`game.path_list`). The calibration (safety stock, pack, cap) is path 0's: it is a decision
taken before the game and not chosen again per path. Path 0's runs have the same keys as
the grid's (from the cache; their measurements from `output/game.json`).

Output `output/paths.json`: per path the demand seed, the forecaster's summary, the keys
and metrics of the runs used (`runs`: short name → key, metrics), "summary": per arm the
min / median / max of the metrics over the paths and, for pairs of arms, "on how many
paths ahead" counts (`COMPARISONS`; ahead means higher in availability, lower in cost and
stock) and the decomposition of spec §4.6 (`decomposition`: forecast_effect =
forecast_floor − rule, policy_effect = forecast − forecast_floor; per path the difference,
the median, the direction counts). The runs are cached, so interrupted work continues
where it stopped: written after every run; a path whose record was written by other code
(`code_digest`) is computed again (the runs still from the cache).
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import calibration, engine, game, metrics
from .constants import N_PATHS

SUMMARY_METRICS = ("availability", "lost_sales_rate", "permanent_loss_rate", "substitution_share",
                   "picking_cost_try", "store_stock_end", "shipped_units", "loose_units", "carton_count", "str",
                   "days_to_sale", "broken_pair_share_pct", "size_deviation", "cut_share_pct",
                   "dc_empty_loss_share_pct")
# (a, b): on how many paths a is ahead of b
COMPARISONS = (("forecast_floor_ref", "rule_ref"), ("forecast_ref", "rule_ref"),
               ("forecast_floor_ref", "forecast_ref"), ("rule_ref", "lumoda_ref"),
               ("forecast_floor_ref", "lumoda_ref"), ("lumoda_unconstrained", "lumoda_ref"))
# The decomposition of spec §4.6: component → (a, b), difference = a − b
DECOMPOSITION = {"forecast_effect": ("forecast_floor_ref", "rule_ref"),
                 "policy_effect": ("forecast_ref", "forecast_floor_ref")}
DECOMPOSITION_METRICS = ("availability", "lost_sales_rate", "store_stock_end")
HIGHER_BETTER = {"availability": True, "picking_cost_try": False, "store_stock_end": False,
                 "lost_sales_rate": False}

# The short run names in the order their Turkish names sort as text (the Turkish edition
# sorts them; the English names sort differently): the arms of `summary` keep that order.
# An unknown name follows, by its text.
_ARM_ORDER = ("rule_ref", "lumoda_unconstrained", "lumoda_ref", "forecast_ref", "forecast_floor_ref")


def _arm_key(name: str) -> tuple:
    return (_ARM_ORDER.index(name), name) if name in _ARM_ORDER else (len(_ARM_ORDER), name)


def code_digest() -> str:
    """The code and data that fix a path's record: the run code digest, the v4
    fingerprint, and `metrics`, `game`, `paths`, which stay outside the run digest."""
    excluded = {Path(m.__file__).name: hashlib.sha256(Path(m.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                for m in (metrics, game, sys.modules[__name__])}
    content = {"run": engine.code_digest(), "data": engine.data_fingerprint(), "excluded": excluded}
    return hashlib.sha256(json.dumps(content, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def summarise(paths: dict) -> dict:
    """Per arm the min / median / max of the metrics over the paths; for pairs of arms on
    how many paths one is ahead."""
    arms = sorted({k for y in paths.values() for k in y.get("runs", {})}, key=_arm_key)
    sm = {"arms": {}, "ahead": {}}
    for arm in arms:
        sm["arms"][arm] = {}
        for m in SUMMARY_METRICS:
            v = np.array([y["runs"][arm]["metrics"][m] for y in paths.values()
                          if arm in y.get("runs", {})], dtype=float)
            if len(v):
                sm["arms"][arm][m] = {"min": float(v.min()), "median": float(np.median(v)),
                                      "max": float(v.max()), "n": int(len(v))}
    for a, b in COMPARISONS:
        pairs = [(y["runs"][a]["metrics"], y["runs"][b]["metrics"]) for y in paths.values()
                 if a in y.get("runs", {}) and b in y.get("runs", {})]
        count = {"path": len(pairs)}
        for m, higher in HIGHER_BETTER.items():
            count[m] = int(sum((x[m] > z[m]) if higher else (x[m] < z[m]) for x, z in pairs))
        sm["ahead"][f"{a}|{b}"] = count
    sm["decomposition"] = decompose(paths)
    return sm


def decompose(paths: dict) -> dict:
    """The decomposition of spec §4.6, per path: forecast_effect = forecast_floor − rule (the
    same floor, a different forecast), policy_effect = forecast − forecast_floor (the same
    forecast, no floor). Per metric the path differences, their median and the direction
    counts (difference > 0 / < 0)."""
    result = {}
    for component, (a, b) in DECOMPOSITION.items():
        result[component] = {}
        for m in DECOMPOSITION_METRICS:
            diff = {p: y["runs"][a]["metrics"][m] - y["runs"][b]["metrics"][m]
                    for p, y in sorted(paths.items()) if a in y.get("runs", {}) and b in y.get("runs", {})}
            v = np.array(list(diff.values()), dtype=float)
            result[component][m] = {"paths": diff, "n": int(len(v)),
                                    "median": float(np.median(v)) if len(v) else None,
                                    "positive": int((v > 0).sum()), "negative": int((v < 0).sum())}
    return result


def run_path(path: int, cal: calibration.Calibration, setup: game.Setup, record: dict, write) -> dict:
    """A path's preparation and five runs; `write()` after every run (the record grows in
    `record`)."""
    t0 = time.perf_counter()
    H = game.preparation(path, setup)
    game_records = game._json_read(Path(setup.output) / "game.json").get("runs", {}) if path == 0 else {}
    record.update({"path": int(path), "demand_seed": H.demand_seed, "lumoda": H.lumoda.meta["key"],
                   "forecast": {a: H.forecast_summary.get(a) for a in ("identity", "rows", "validation_deviance",
                                                                       "validation_deviance_lag1",
                                                                       "validation_deviance_mean4")}})
    runs = record.setdefault("runs", {})
    for short, s in game.path_list(path):
        previous = runs.get(short) or game_records.get(s.name)
        _, e = game.run_one(s, H, cal, setup, previous)
        runs[short] = {k: e[k] for k in ("key", "measure_code", "arm", "buy_level", "settings", "metrics", "line",
                                         "engine_seconds", "peak_memory_gb", "shipment_diff", "run_spec")}
        write()
    record["duration"] = round(time.perf_counter() - t0, 1)
    return record


def run(n: int = N_PATHS, setup: game.Setup | None = None, cal: calibration.Calibration | None = None) -> dict:
    """`n` paths (0 … n−1), in sequence; writes `output/paths.json` after every run."""
    setup = setup or game.Setup()
    cal = cal or calibration.read()
    paths_file = Path(setup.output) / "paths.json"
    record = game._json_read(paths_file)
    record.update({"n": int(n), "base": game.DEMAND_SEED_BASE, "arms": list(game.PATH_ARMS)})
    paths = record.setdefault("paths", {})
    code = code_digest()
    for key in [k for k, v in paths.items() if v.get("code") != code]:
        print(f"path {key}: the record is from other code or another v4 file; it will be computed again",
              flush=True)
        del paths[key]

    def write():
        record["summary"] = summarise({k: v for k, v in paths.items() if int(k) < n})
        game._json_write(paths_file, record)

    for path in range(n):
        y = paths.get(str(path))
        if y is not None and y.get("done"):
            continue
        y = paths.setdefault(str(path), {"code": code})
        run_path(path, cal, setup, y, write)
        y["done"] = True
        write()
        print(f"path {path}: {y['duration']:.0f} s", flush=True)
    engine.world.cache_clear()
    write()
    return record


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    game.keep_awake()
    run()


if __name__ == "__main__":
    main()
