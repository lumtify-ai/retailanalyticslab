"""Alternative demand paths: the same world, another customer stream (spec §4.5).

    ..\\..\\.venv\\Scripts\\python -m repeat_order.paths     # 5 paths, sequential; output/paths.json

Path p's demand seed is `game.demand_seed(p, base)` (path 0 the published world; p > 0
`base + p`); the world and the operations draws are the same on every path. Every path
produces its own realised history (Lumoda's policies) and redoes the whole learning
(curve, uncertainty, p_md, candidate model, decision-time multipliers) from that
history with path 0's code (`game.preparation`); then it runs five arms
(`game.path_list`: no_rpt, current, frr3, recommend, oracle; current also with today's
allocation). The allocation rule is path 0's SS24 choice (`output/game.json`; not chosen
again per path: the choice is a decision taken before the game, spec §3.6 grid). Path
0's runs have the same keys as the main grid's (from the cache).

Output: path × season × (arm|rule) → metric (`game.METRIC_FIELDS`) and "summary": per
pair the min / median / max of the metrics over the paths, and on how many paths the
`recommend` arm is ahead of current and frr3 in profit difference (against no_rpt).
Runs are cached, so interrupted work goes on from where it stopped: a path finished in
the JSON is skipped if its record's `code` (`code_digest`: the run code digest, the v4
fingerprint, this module, `metrics`, the `prepare` code) equals today's, otherwise it
is computed again (the runs still come from the cache if their keys did not change).
Every path's record also carries the keys of the runs it used (`keys`, `lumoda`); the
report compares path 0's with the game runs'.
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import engine, game, metrics, prepare

OUTPUT = game.OUTPUT / "paths.json"
N_PATHS = 5
SUMMARY_METRICS = ("d_profit", "profit", "recovered", "recovered_permanent", "recovered_substituted", "rpt",
                   "rpt_options", "rpt_wasted", "false_alarm", "missed")


def code_digest() -> str:
    """The code and data that fix a path's record: the run code digest
    (`engine.code_digest`; game included), the v4 fingerprint, the measurement and this
    module (`metrics`, `paths`, outside the run digest), the daily table's code
    (`prepare.code_digest`)."""
    outside = {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
               for p in (Path(metrics.__file__), Path(__file__))}
    content = {"run": engine.code_digest(), "data": engine.data_fingerprint(), "outside": outside,
               "prepare": prepare.code_digest()}
    return hashlib.sha256(json.dumps(content, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def run_path(path: int, best: str, base: int = game.DEMAND_BASE) -> dict:
    """A path's preparation, five arms and season summaries."""
    t0 = time.perf_counter()
    H = game.preparation(path, base=base)
    K = game.all_arms(H, pairs=game.path_list(best))
    lrn = H.learnt
    result = {
        "path": int(path), "demand_seed": H.demand_seed, "best": best,
        "learning": {G: {"training_rows": int(lrn.models[G].n), "training_positive": int(lrn.models[G].positive),
                         "mu": {str(h): v for h, v in lrn.uncertainty[G].mu.items()},
                         "sigma": {str(h): v for h, v in lrn.uncertainty[G].sigma.items()}}
                     for G in game.GAME},
        "season": {G: game.table_dict(game.summary_table(K, G)) for G in game.GAME},
        "lumoda": H.run.meta["key"],
        "keys": {f"{arm}|{rule}": k.meta["key"] for (arm, rule), k in K.items()},
    }
    result["duration"] = round(time.perf_counter() - t0, 1)
    return result


def summarise(paths: dict, best: str) -> dict:
    """Per pair the min / median / max of the metrics over the paths; on how many paths
    `recommend` is ahead of the other arms in profit difference."""
    sz = {}
    for G in game.GAME:
        pairs = sorted({c for p in paths.values() for c in p["season"][G]})
        sz[G] = {}
        for c in pairs:
            sz[G][c] = {}
            for m in SUMMARY_METRICS:
                v = [p["season"][G][c].get(m) for p in paths.values() if c in p["season"][G]]
                v = np.array([x for x in v if x is not None], dtype=float)
                if len(v):
                    sz[G][c][m] = {"min": float(v.min()), "median": float(np.median(v)),
                                   "max": float(v.max()), "n": int(len(v))}
        rec = f"recommend|{best}"
        for rival in (f"current|{best}", "current|a", f"frr3|{best}"):
            pairs_ = [(p["season"][G][rec]["d_profit"], p["season"][G][rival]["d_profit"]) for p in paths.values()
                      if rec in p["season"][G] and rival in p["season"][G]]
            sz[G][f"recommend_ahead|{rival}"] = {"paths": len(pairs_), "ahead": int(sum(a > b for a, b in pairs_))}
    return sz


def run(n: int = N_PATHS, base: int = game.DEMAND_BASE, best: str | None = None,
        output: Path = OUTPUT) -> dict:
    """`n` paths (0 … n−1), sequential; writes `output` after every path. Without
    `best`, path 0's choice in `output/game.json` (if missing, the choice is run)."""
    if best is None:
        gj = game.OUTPUT / "game.json"
        if gj.exists():
            best = json.loads(gj.read_text(encoding="utf-8"))["best"]
        else:
            best = game.allocation_choice(game.preparation(0, base=base))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    record = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
    if record.get("base") != base or record.get("best") != best:
        record = {}
    record.update({"base": int(base), "n": int(n), "best": best})
    paths = record.setdefault("paths", {})
    code = code_digest()
    for key in [k for k, v in paths.items() if v.get("code") != code]:
        print(f"path {key}: recorded with other code or another v4 file; to be computed again", flush=True)
        del paths[key]
    for path in range(n):
        if str(path) in paths:
            continue
        s = run_path(path, best, base)
        s["code"] = code
        paths[str(path)] = s
        record["summary"] = summarise(paths, best)
        output.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"path {path}: {s['duration']:.0f} s", flush=True)
    record["summary"] = summarise({k: v for k, v in paths.items() if int(k) < n}, best)
    output.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    return record


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    run()


if __name__ == "__main__":
    main()
