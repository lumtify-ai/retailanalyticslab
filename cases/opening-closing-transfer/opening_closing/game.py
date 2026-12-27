"""The grid: the event × arm × path runs and their measurement.

    python -m opening_closing.game run --path 0 --path 1 [--block main|sensitivity] [--event S077] [--arm cut]
    python -m opening_closing.game measure            # output/result.json from the cache (does not run)
"""

import argparse
import json
import time
from functools import partial
from pathlib import Path

from opening_closing import constants as c
from opening_closing import engine, metrics
from opening_closing import simulation as sim
from opening_closing.closure import Distribute, DistributeOpt, Replenishment
from opening_closing.controls import SeasonRule, ValuedDistribute, ValuedOpening
from opening_closing.delivery import Delivery
from opening_closing.fill import FillCapped
from opening_closing.opening import Opt, Reserve, Rule, SimilarDC

OUTPUT = Path(__file__).resolve().parents[1] / "output"
RESULT = OUTPUT / "result.json"
HEADLINE = {c.OPENING: "rule", c.CLOSURE: "reduce_distribute"}
OPENING_ARMS = ("similar_dc", "reserve", "rule", "season_rule", "valued_rule", "capped_56", "capped_value", "opt")
SEASON_START_ARMS = ("reserve", "rule")
CLOSURE_ARMS = ("cut", "reduce", "distribute", "reduce_distribute", "reduce_valued", "reduce_opt")
_SETTING = {"horizon": "horizon", "route": "route_threshold"}


def hooks(w, event: c.Event, arm: str) -> dict:
    m = sim.store_index(w, event.store)
    if event.kind == c.OPENING:
        if arm == "reserve":
            r = Reserve(m, sim.decision_day(w, event))
            return {"opening": r, "replenishment": r.replenishment}
        if arm.startswith("rule_"):
            _, kind, value = arm.split("_")
            return {"opening": Delivery(Rule(**{_SETTING[kind]: int(value)}))}
        if arm == "similar_dc":
            return {"opening": SimilarDC()}
        return {"opening": Delivery({"rule": Rule, "opt": Opt, "season_rule": SeasonRule,
                                     "valued_rule": ValuedOpening,
                                     "capped_56": partial(FillCapped, c.HORIZON),
                                     "capped_value": partial(FillCapped, c.CONTINUITY_HORIZON)}[arm]())}
    reduce = {"replenishment": Replenishment("reduce", m)}
    lumoda_closure = engine.lumoda("closure")
    if arm.startswith("reduce_distribute_"):
        _, _, kind, value = arm.split("_")
        return {**reduce, "closure": Distribute(**{_SETTING[kind]: int(value)})}
    return {"cut": {"replenishment": Replenishment("cut", m), "closure": lumoda_closure},
            "reduce": {**reduce, "closure": lumoda_closure},
            "distribute": {"closure": Distribute()},
            "reduce_distribute": {**reduce, "closure": Distribute()},
            "reduce_valued": {**reduce, "closure": ValuedDistribute()},
            "reduce_opt": {**reduce, "closure": DistributeOpt()}}[arm]


def arms(event: c.Event, block: str) -> list[str]:
    if block == "main":
        if event.kind == c.CLOSURE:
            return list(CLOSURE_ARMS)
        return list(OPENING_ARMS if event.mid_season else SEASON_START_ARMS)
    head = HEADLINE[event.kind]
    if not event.mid_season:
        return []
    return ([f"{head}_horizon_{u}" for u in c.HORIZONS if u != c.HORIZON]
            + [f"{head}_route_{r}" for r in c.ROUTE_THRESHOLDS if r != c.ROUTE_THRESHOLD])


def grid(paths, blocks, events=None, chosen=None) -> list[tuple]:
    return [(y, e, k) for y in paths for b in blocks if b == "main" or y == 0
            for e in c.EVENTS.values() if events is None or e.store in events
            for k in arms(e, b) if chosen is None or k in chosen]


def run(jobs) -> list[dict]:
    w, t, result = sim.world(), None, []
    for y, event, name in jobs:
        if t is None or t.path != y:
            t = None
            t = sim.base(y)
        t0 = time.perf_counter()
        r = metrics.measure(t, sim.arm(t, event, name, hooks(w, event, name)), w, event)
        result.append(r)
        print(f"p{y} {event.store} {name:<28} net {r['net_medium'] / 1e3:9.1f} k TRY | seasonal {r['d_seasonal_revenue'] / 1e3:9.1f} | "
              f"continuity profit {r['d_continuity_profit'] / 1e3:9.1f} | transport {r['d_transport_medium'] / 1e3:8.1f} | "
              f"{time.perf_counter() - t0:5.0f} s", flush=True)
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=("run", "measure"))
    p.add_argument("--path", type=int, action="append")
    p.add_argument("--block", action="append", choices=("main", "sensitivity"))
    p.add_argument("--event", action="append")
    p.add_argument("--arm", action="append")
    p.add_argument("--present", action="store_true", help="measure: only the runs already in the cache (an interim look)")
    a = p.parse_args()
    if a.job == "run":
        run(grid(a.path or c.PATHS, a.block or ("main", "sensitivity"), a.event, a.arm))
        return
    jobs = grid(c.PATHS, ("main", "sensitivity"))
    if a.present:
        jobs = [(y, e, k) for y, e, k in jobs if any(sim.RUNS.glob(f"{e.store}_{k}_p{y}_*"))]
    result = run(jobs)
    target = RESULT.with_name("interim.json") if a.present else RESULT
    target.write_text(json.dumps({"code": sim.code_digest(), "rows": result}, ensure_ascii=False, indent=1, default=float),
                      encoding="utf-8")


if __name__ == "__main__":
    main()
