"""Sensitivity: the repeat order takes room from the supplier's season capacity too. Added after the first results were seen, on a
question of the independent review; it is not the headline.

In the generator and in the main runs capacity limits the initial order only. Here the repeat order of every decision option is cut
to what the initial orders leave of its supplier's capacity in that season (if what is left is under the minimum order quantity, no
order is placed). The rule is the same in every arm, Lumoda's too. `total_reserved`: the total cost that keeps room for the expected
repeat order from the start, when it spreads the orders (repeat ÷ initial buy per origin × wave in the closed season).

    python -m supplier_performance.capacity [--path 0 --path 1] [--arm total]
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from supplier_performance import constants as c
from supplier_performance import engine, game, selection

# arm → (assignment, is the repeat order to the Far East open)
ARMS = {"lumoda": ("lumoda", True), "lumoda_no_far_repeat": ("lumoda", False), "wide_no_far_repeat": ("wide", False),
        "total": ("total", True), "total_reserved": ("total_reserved", True)}


def runs() -> Path:
    return game.OUTPUT / "runs_capacity"


class CapacityRepeat:
    def __init__(self, w, far_repeat: bool):
        self.inner = engine.lumoda_repeat() if far_repeat else engine.NoFarRepeat(w)
        self.decision, self.supplier = engine.decision_options(w), w.supplier_index
        self.season, _ = pd.factorize(w.options["season_code"])
        self.moq = w.suppliers["moq_per_option"].to_numpy()
        cap = w.hidden_suppliers["season_capacity_units"].to_numpy()
        initial = np.zeros((self.season.max() + 1, len(cap)))
        for x in w.initial_orders:
            if self.decision[x["option"]]:
                initial[self.season[x["option"]], self.supplier[x["option"]]] += x["units"].sum()
        self.remaining = np.maximum(cap - initial, 0).astype(np.int64)

    def __call__(self, view) -> dict:
        r = {}
        for o, a in sorted(self.inner(view).items()):
            if self.decision[o]:
                y = (self.season[o], self.supplier[o])
                a = min(int(np.sum(a)), int(self.remaining[y]) // 10 * 10)
                if a < self.moq[self.supplier[o]]:
                    continue
                self.remaining[y] -= a
            r[o] = a
        return r


def expected_repeat(b: selection.Info, opt: pd.DataFrame) -> np.ndarray:
    """[n, S] the expected repeat order as a ratio of the initial buy's units (from the season closed before the decision day)."""
    g = b.repeat.groupby(["origin", "wave"])[["repeat", "initial"]].sum()
    d = (g["repeat"] / g["initial"]).unstack("wave").reindex(b.suppliers["origin"]).fillna(0.0)
    return np.where((opt["line"] == "Collection").to_numpy()[:, None], d[opt["wave"]].to_numpy().T, 0.0)


def reserving_assignment() -> np.ndarray:
    w, b = engine.lumoda_world(), game.info()
    decision = engine.decision_options(w)
    opt, product, demand = game.inputs()
    place = Path(str(game._assignment_path("total_reserved")).replace(".npy", f"_{_digest()}.npy"))
    if not place.exists():
        a = w.supplier_index.copy()
        a[decision] = assign_loaded(selection.arm_cost("total", b, opt), product * demand, demand[:, None] * (1 + expected_repeat(b, opt)),
                                    opt["season_code"].to_numpy(), w.hidden_suppliers["season_capacity_units"].to_numpy(), w.supplier_index[decision])
        place.parent.mkdir(parents=True, exist_ok=True)
        np.save(place, a)
    return np.load(place)


def assign_loaded(x, value, load, season, capacity, lumoda) -> np.ndarray:
    """Like `selection.assign`, but the load depends on the supplier: [n, S]."""
    chosen, S = lumoda.copy(), x.shape[1]
    for z in np.unique(season):
        i = np.flatnonzero(season == z)
        r = np.arange(len(i))
        xz = np.where(np.isfinite(x[i]), x[i], np.inf)
        xz[r, lumoda[i]] = np.where(np.isfinite(xz[r, lumoda[i]]), xz[r, lumoda[i]], 1e3)
        a, s = np.nonzero(np.isfinite(xz))
        k, y = np.arange(len(a)), load[i]
        cap = np.maximum(capacity, np.bincount(lumoda[i], weights=y[r, lumoda[i]], minlength=S))
        scale = y.mean()
        m = milp((value[i][a] / value[i].mean()) * xz[a, s], integrality=np.ones(len(a)), bounds=Bounds(0, 1), constraints=[
            LinearConstraint(coo_array((np.ones(len(a)), (a, k)), shape=(len(i), len(a))), 1, 1),
            LinearConstraint(coo_array((y[a, s] / scale, (s, k)), shape=(S, len(a))), -np.inf, cap / scale)],
            options={"mip_rel_gap": 1e-3, "node_limit": 2000})
        if m.x is None:
            raise RuntimeError(f"{z}: the assignment could not be solved ({m.message})")
        pick = m.x > 0.5
        chosen[i[a[pick]]] = s[pick]
    return chosen


def _digest() -> str:
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]


def assignment(name: str) -> np.ndarray | None:
    return None if name == "lumoda" else reserving_assignment() if name == "total_reserved" else game.assignment(name)


def run(arm: str, path: int) -> pd.DataFrame:
    name, far_repeat = ARMS[arm]
    a = assignment(name)
    h = hashlib.sha256((_digest() + engine.code_digest() + str(path)).encode() + (b"" if a is None else a.astype(np.int64).tobytes())).hexdigest()[:16]
    place = runs() / f"{arm}_p{path}_{h}.parquet"
    if not place.exists():
        w = engine.world(a, path)
        d = engine.summary(w, engine.simulate(w, CapacityRepeat(w, far_repeat), path))
        place.parent.mkdir(parents=True, exist_ok=True)
        temporary = place.with_suffix(".tmp")
        d.to_parquet(temporary, index=False)
        temporary.replace(place)
        print(f"p{path} {arm}", flush=True)
    return pd.read_parquet(place)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--path", type=int, action="append")
    p.add_argument("--arm", action="append")
    a = p.parse_args()
    for arm in a.arm or ARMS:
        for y in a.path or c.PATHS:
            run(arm, y)


if __name__ == "__main__":
    main()
