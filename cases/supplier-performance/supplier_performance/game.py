"""Arms × paths.

    python -m supplier_performance.game run [--path 0 --path 1] [--arm total]
    python -m supplier_performance.game assign               # the assignments only (runs nothing), prints a summary
"""

import argparse
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from supplier_performance import constants as c
from supplier_performance import data, engine, referee, selection

OUTPUT = Path(__file__).resolve().parents[1] / "output"

# arm → (assignment rule, is the repeat order to the Far East open)
ARMS = {
    "lumoda": (None, True), "lumoda_no_far_repeat": (None, False),
    **{k: (k, True) for k in selection.ARMS}, "wide_no_far_repeat": ("wide", False),
    "total_no_far_repeat": ("total", False),     # added after the first results were seen: the two steps of the proposal together
    "oracle_price": ("oracle_price", True), "oracle_total": ("oracle_total", True),
}


@lru_cache(maxsize=1)
def info() -> selection.Info:
    return selection.learn(data.connect())


@lru_cache(maxsize=1)
def inputs() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """The decision options, their unit values whoever makes them, their plan demand."""
    w = engine.lumoda_world()
    decision = engine.decision_options(w)
    opt = w.options[decision].reset_index(drop=True)
    return opt, info().price.product_level(opt), engine.plan_forecast(w)[decision]


def _assignment_path(rule: str) -> Path:
    h = hashlib.sha256(engine.code_digest().encode())
    for m in ("constants", "ordering", "data", "scorecard", "selection", "referee"):
        h.update((engine.PACKAGE / f"{m}.py").read_bytes().replace(b"\r\n", b"\n"))
    return OUTPUT / "assignments" / f"{rule}_{h.hexdigest()[:12]}.npy"


@lru_cache(maxsize=None)
def assignment(rule: str | None) -> np.ndarray | None:
    """[O] supplier index; Lumoda's for the options outside the decision. Worked out once, the same on every path."""
    if rule is None:
        return None
    place = _assignment_path(rule)
    if place.exists():
        return np.load(place)
    w, b = engine.lumoda_world(), info()
    decision = engine.decision_options(w)
    opt, product, demand = inputs()
    x = selection.arm_cost(rule, b, opt, referee.truth(w, opt) if rule.startswith("oracle") else None)
    a = w.supplier_index.copy()
    a[decision] = selection.assign(x, product * demand, demand, opt["season_code"].to_numpy(),
                                   w.hidden_suppliers["season_capacity_units"].to_numpy(), w.supplier_index[decision])
    place.parent.mkdir(parents=True, exist_ok=True)
    np.save(place, a)
    return a


def run(arm: str, path: int) -> pd.DataFrame:
    rule, far_repeat = ARMS[arm]
    return engine.run(arm, assignment(rule), path, far_repeat=far_repeat)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=("run", "assign"))
    p.add_argument("--path", type=int, action="append")
    p.add_argument("--arm", action="append")
    a = p.parse_args()
    if a.job == "assign":
        w = engine.lumoda_world()
        k = engine.decision_options(w)
        for rule in dict.fromkeys(x for x, _ in ARMS.values() if x):
            t = assignment(rule)[k]
            d = pd.Series(w.suppliers["origin"].to_numpy()[t]).value_counts(normalize=True).round(2).to_dict()
            print(f"{rule:<14} changed {100 * (t != w.supplier_index[k]).mean():.0f}%  {d}")
        return
    for y in a.path or c.PATHS:
        for arm in a.arm or ARMS:
            run(arm, y)


if __name__ == "__main__":
    main()
