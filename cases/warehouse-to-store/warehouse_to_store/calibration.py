"""Calibration (spec §4.4): choosing the parameters in the same window one year earlier
(AW24, `CAL_START`…`CAL_END`), without ever looking at the game window.

    cap = reference_cap(con)                           # no run, from the published data
    k = calibrate(run_fn, cap)                         # ≤ 18 runs
    write(k, OUTPUT / "calibration.json"); k = read(...)
    settings = k.reference_settings()                  # the reference point in the game window

**The run is injected.** This module is a decision module: it does not import the engine
(`tests/test_leak.py`; Ruling R5). `run_fn(name, settings) -> dict` does the run;
`settings` is the arm's `Settings` (the window always `CAL_START…CAL_END`; outside it the
arm is Lumoda), and the returned dictionary holds at least `availability` (percent),
`picking_cost_try`, `store_stock_end`. The real runner is `game.calibration_runner` (the
`rule` arm, path 0, buy 1.0; `python -m warehouse_to_store.game calibration`).

**Method** (v2's pattern, Ruling R23):

1. Target: the statistical family (Z = 1.65) runs **unconstrained** (cap ∞, no carton
   obligation); its availability is the target. The families measure target setting, the
   DC constraint is separate (v2's "no cartons + unlimited capacity" would in v4 mean
   shipping only loose stock under the rule that cartons are not opened).
2. The fixed (`FIXED_GRID`, units) and ros (`ROS_GRID`, days) grids under the same
   condition; from each family the value nearest the target (`nearest`; on a tie the
   smaller value).
3. The chosen family: among the three families' chosen values, the one with the lowest
   store stock at the end of the window (the same availability with the least stock).
4. Pack: with the chosen family's safety stock, at the reference cap, constrained; the A
   grid α × β, the B grid γ; from each "the cheapest within 1 point of the best
   availability" (`cost_choice`). C = A ∧ B, with the chosen parameters (not run; the
   game's pack sweep measures it). The chosen pack rule: by the same criterion between
   the chosen A and B.

Budget 1 + 4 + 5 + 6 + 2 = 18 runs (Ruling R25: ros 6 and β 4 added, so that the "nearest
the target" choice is not beaten by the coarseness of the grid; β 3 was the edge of the
grid). The choices come from in-window metrics only.

**Reference cap** (spec §3.5): `CAP_RATIO` × Lumoda's mean weekly replenishment units in
the window (published `shipment`, destination a physical store), rounded down. The
mean's denominator is the number of Mondays in the window (a week without shipments
counts 0).

**The result** is written to `output/calibration.json` (`write`/`read`); the `Settings`
defaults do not change (Ruling R20), the game and later tasks pass the values from this
file explicitly.
"""

import json
import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from . import source
from .allocation import PackRule
from .constants import CAL_END, CAL_START, CAP_RATIO, GAME_END, GAME_START, OUTPUT
from .need import SafetyStock
from .policy import Settings

WINDOW = (CAL_START, CAL_END)
FIXED_GRID = (1, 2, 3, 4)            # units
ROS_GRID = (3, 5, 6, 7, 10)          # days × rate (Ruling R25: 6 added)
ALPHA_GRID = (0.4, 0.6)
BETA_GRID = (2, 3, 4)                # Ruling R25: 4 added (3 was the edge of the grid)
GAMMA_GRID = (0.5, 0.75)
THRESHOLD_PTS = 1.0                  # in the cost choice: availability closeness to the best
FAMILIES = ("fixed", "ros", "statistical")
REQUIRED_METRICS = ("availability", "picking_cost_try", "store_stock_end")
FILE = OUTPUT / "calibration.json"


# ---------------------------------------------------------------------------
# Pure choice
# ---------------------------------------------------------------------------


def nearest(values: dict, target: float):
    """The key of `values` (key → measurement) nearest `target`; on a tie the smaller key
    (a scan in ascending order + a strict `<`)."""
    best_key, best_gap = None, None
    for key in sorted(values):
        gap = abs(values[key] - target)
        if best_gap is None or gap < best_gap:
            best_key, best_gap = key, gap
    return best_key


def cost_choice(rows: list[dict], threshold: float = THRESHOLD_PTS) -> dict:
    """Among the rows whose availability does not fall `threshold` points below the best,
    the one with the smallest `picking_cost_try` (on a tie the first row)."""
    floor = max(s["availability"] for s in rows) - threshold
    return min((s for s in rows if s["availability"] >= floor), key=lambda s: s["picking_cost_try"])


# ---------------------------------------------------------------------------
# Reference cap
# ---------------------------------------------------------------------------


def _monday_count(start: date, end: date) -> int:
    first = start + timedelta(days=(7 - start.weekday()) % 7)
    return 0 if first > end else (end - first).days // 7 + 1


def reference_cap(con, start: date = CAL_START, end: date = CAL_END, ratio: float = CAP_RATIO) -> int:
    """⌊`ratio` × mean weekly replenishment units⌋ (`[start, end]`, physical stores,
    published `shipment`; the denominator the number of Mondays in the window)."""
    start, end = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    n = _monday_count(start, end)
    if n == 0:
        raise ValueError(f"no Monday in the window: {start} … {end}")
    total = float(source.weekly_replenishment(con, start, end)["units"].sum())
    return math.floor(ratio * total / n)


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Calibration:
    """The calibration's choices (module note). `table`: one row per run (`stage`, `name`,
    `family`, `value`, `pack`, `alpha`, `beta`, `gamma` + `run_fn`'s metrics)."""

    safety_stock: dict[str, SafetyStock]
    pack: dict[str, PackRule]
    chosen_family: str
    chosen_pack: str
    cap: int
    target_availability: float
    table: pd.DataFrame = field(repr=False)

    def reference_settings(self, *, window: tuple[date, date] = (GAME_START, GAME_END), **extra) -> Settings:
        """The arm settings of the reference point (the chosen pack, the reference cap, the
        chosen family); the `extra` fields override (e.g. `cap`, `priority`, `pack`)."""
        fields = {"pack": self.pack[self.chosen_pack], "cap": self.cap,
                  "safety_stock": self.safety_stock[self.chosen_family], "window": window, **extra}
        return Settings(**fields)


def calibrate(run_fn, cap: int) -> Calibration:
    """The method of the module note; `run_fn(name, settings) -> dict` once per run."""
    rows: list[dict] = []

    def measure(stage: str, name: str, settings: Settings, **label) -> dict:
        metric = dict(run_fn(name, settings))
        missing = [o for o in REQUIRED_METRICS if o not in metric]
        if missing:
            raise KeyError(f"run_fn metric missing ({name}): {missing}")
        k = settings.pack_rule()
        row = {"stage": stage, "name": name, "family": settings.safety_stock.family,
               "value": float(settings.safety_stock.value),
               "pack": k.name, "alpha": k.alpha, "beta": k.beta, "gamma": k.gamma, **label, **metric}
        rows.append(row)
        return row

    def unconstrained(ss: SafetyStock) -> Settings:
        return Settings(unconstrained=True, safety_stock=ss, window=WINDOW)

    # 1. target: the statistical family, unconstrained
    statistical = SafetyStock("statistical")
    target_row = measure("target", "cal_ss_statistical", unconstrained(statistical))
    target = float(target_row["availability"])

    # 2. the fixed and ros grids, nearest the target
    chosen = {"statistical": (statistical, target_row)}
    for family, grid in (("fixed", FIXED_GRID), ("ros", ROS_GRID)):
        grid_rows = {d: measure(family, f"cal_ss_{family}_{d}", unconstrained(SafetyStock(family, d)))
                     for d in grid}
        d = nearest({d: s["availability"] for d, s in grid_rows.items()}, target)
        chosen[family] = (SafetyStock(family, d), grid_rows[d])

    # 3. family: the lowest store stock at the end of the window (on a tie the FAMILIES order)
    chosen_family = min(FAMILIES, key=lambda a: chosen[a][1]["store_stock_end"])
    ss = chosen[chosen_family][0]

    # 4. pack grids: the chosen family, the reference cap, constrained
    def constrained(rule: PackRule) -> Settings:
        return Settings(pack=rule, cap=float(cap), safety_stock=ss, window=WINDOW)

    a_rows = [measure("pack_A", f"cal_pack_A_{a}_{b}_{chosen_family}", constrained(PackRule("A", alpha=a, beta=b)))
              for a in ALPHA_GRID for b in BETA_GRID]
    a_choice = cost_choice(a_rows)
    b_rows = [measure("pack_B", f"cal_pack_B_{g}_{chosen_family}", constrained(PackRule("B", gamma=g)))
              for g in GAMMA_GRID]
    b_choice = cost_choice(b_rows)
    pack = {"A": PackRule("A", alpha=a_choice["alpha"], beta=int(a_choice["beta"])),
            "B": PackRule("B", gamma=b_choice["gamma"])}
    pack["C"] = PackRule("C", alpha=pack["A"].alpha, beta=pack["A"].beta, gamma=pack["B"].gamma)
    chosen_pack = cost_choice([a_choice, b_choice])["pack"]

    return Calibration(
        safety_stock={a: chosen[a][0] for a in FAMILIES},
        pack=pack,
        chosen_family=chosen_family,
        chosen_pack=chosen_pack,
        cap=int(cap),
        target_availability=target,
        table=pd.DataFrame(rows),
    )


# ---------------------------------------------------------------------------
# File
# ---------------------------------------------------------------------------


def _json_value(x):
    if isinstance(x, float) and math.isnan(x):
        return None
    if hasattr(x, "item"):                       # a numpy scalar
        return _json_value(x.item())
    return x


def to_dict(k: Calibration) -> dict:
    """The form that goes to JSON."""
    return {
        "window": [WINDOW[0].isoformat(), WINDOW[1].isoformat()],
        "cap": k.cap,
        "target_availability": k.target_availability,
        "safety_stock": {a: {"family": g.family, "value": float(g.value)} for a, g in k.safety_stock.items()},
        "pack": {a: {"name": c.name, "alpha": c.alpha, "beta": c.beta, "gamma": c.gamma} for a, c in k.pack.items()},
        "chosen_family": k.chosen_family,
        "chosen_pack": k.chosen_pack,
        "table": [{s: _json_value(v) for s, v in r.items()} for r in k.table.to_dict("records")],
    }


def from_dict(d: dict) -> Calibration:
    return Calibration(
        safety_stock={a: SafetyStock(g["family"], g["value"]) for a, g in d["safety_stock"].items()},
        pack={a: PackRule(c["name"], alpha=c["alpha"], beta=c["beta"], gamma=c["gamma"]) for a, c in d["pack"].items()},
        chosen_family=d["chosen_family"],
        chosen_pack=d["chosen_pack"],
        cap=int(d["cap"]),
        target_availability=float(d["target_availability"]),
        table=pd.DataFrame(d["table"]),
    )


def write(k: Calibration, path: Path = FILE, **extra) -> Path:
    """Writes `k` (and the `extra` fields, e.g. the duration) as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**to_dict(k), **extra}, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def read(path: Path = FILE) -> Calibration:
    return from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
