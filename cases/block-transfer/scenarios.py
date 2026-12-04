"""Builds the demo scenarios (run by hand; NOT part of the build — site spec §7).

    ..\\..\\.venv\\Scripts\\python scenarios.py

16 (donor floor × receiver cap) cells × 2 methods. Plans are read from the
`output/plans` cache. A cold run (empty cache), measured in the Turkish edition: 0.9 s
to 17.7 min per MIP cell, ~2–3 hours in all (machine load or sleep lengthens the wall
clock: in one run the 26|14 cell took 70 min and gave the same plan); minutes with the
cache filled. `python -m block_transfer.prep` must have run first (the Simple loss
table).

Each result carries `summary` (the measures Demo.astro draws, in this file's order)
and, at result level, `status` (and `gap_pct` for the MIP); Demo does not draw them.
The capture measure looks forward: how much of the loss in the 8 weeks after the
decision date the goods the plan moves covered (`measure`, the Simple loss table).
"""
import json
import subprocess
from dataclasses import replace
from datetime import date
from itertools import product
from pathlib import Path

import pandas as pd

from block_transfer import evaluation, measure, prep
from block_transfer.core import data
from block_transfer.core.parameters import Parameters

PARAMETERS = [
    {
        "name": "donor_cover_floor",
        "label": "Minimum cover at the sending store (weeks)",
        "values": [6, 14, 18, 26],
    },
    {
        "name": "receiver_cover_cap",
        "label": "Maximum cover at the receiving store (weeks)",
        "values": [0, 3, 6, 14],
        # 0 = the third gate is off; a receiver can only be broken or without stock.
        # This is the published reference scenario.
        "value_labels": {"0": "off"},
    },
    {"name": "method", "label": "Solution method", "values": ["greedy", "mip"]},
]
ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
CACHE = OUTPUT / "plans"
TARGET = ROOT.parents[1] / "site" / "src" / "data" / "scenarios" / "block-transfer.json"
MEASURE_WEEKS = Parameters().measure_weeks
CONSERVATION_TOLERANCE_TRY = 0.5   # the MIP's net gain may be at most this much below greedy's

# Demo.astro prints the measures in the dictionary's insertion order: the headline
# measures (net gain and capture) on top, the solve time at the bottom. The order is
# set here; the component knows no order.
MEASURE_ORDER = ["option_count", "units_moved", "route_count", "stores_emptied",
                 "net_gain_try", "lost_sales_captured_pct", "solve_time_s"]


def _version() -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        sha = "local"
    return f"{sha} {date.today().isoformat()}"


def measurement_ground(con, decision: date, loss: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The two tables prepared once for the measurement: the window loss inside the
    universe (Simple) and the donors' net sales in the window. The universe is
    `bt_store`: the stores the plan can touch."""
    data.views(con, decision)
    universe = set(con.execute("select store_id from bt_store").df()["store_id"].astype(str))
    return (measure.loss_table(loss, decision, MEASURE_WEEKS, universe, "lost_sales"),
            measure.donor_sales(con, decision, MEASURE_WEEKS))


def measure_plan(con, decision: date, moves: pd.DataFrame, ground) -> measure.Measurement:
    loss_t, sales = ground
    return measure.measure(measure.moved(con, moves, decision), loss_t, sales)


def reference_measurement(con, decision: date, loss: pd.DataFrame,
                          cache: Path | None = None) -> measure.Measurement:
    """The forward-looking measurement of the articles' reference plan (default
    parameters, greedy). The profit layer's measured points (p_receiver, p_donor)
    come from here."""
    plan, _ = evaluation.pipeline(con, decision, Parameters(), "greedy", cache=cache)
    return measure_plan(con, decision, plan.moves, measurement_ground(con, decision, loss))


def _cell(con, decision: date, ground, floor, cap, method: str, cache: Path | None) -> dict:
    """One (floor, cap, method) cell: the result dictionary + `net` (for the conservation check)."""
    key = f"{floor}|{cap}|{method}"
    p = replace(Parameters(), donor_cover_floor=float(floor), receiver_cover_cap=float(cap))
    plan, summary = evaluation.pipeline(con, decision, p, method, cache=cache)
    if plan.status == "error":
        raise RuntimeError(f"{key}: the solver found no solution (status 'error'); stopped")
    o = measure_plan(con, decision, plan.moves, ground)
    summary = {**summary, "lost_sales_captured_pct": round(o.capture * 100, 1)}
    result = {
        "summary": {name: summary[name] for name in MEASURE_ORDER},
        "status": summary["status"],
        "rows": [],
    }
    if summary["gap_pct"] is not None:
        result["gap_pct"] = summary["gap_pct"]
    return result


def build(con, decision: date, loss: pd.DataFrame, cache: Path | None = None) -> dict:
    """16 cells × 2 methods. `loss`: the Simple loss table (`prep.read_loss`).

    Checks: `RuntimeError` if the solver says 'error'; `RuntimeError` if in a cell
    the MIP, with status 'optimal' or 'limit', gives a net gain more than
    `CONSERVATION_TOLERANCE_TRY` below greedy's (MIP ≥ greedy is not a structural
    guarantee; it is checked here)."""
    ground = measurement_ground(con, decision, loss)
    results = {}
    for floor in PARAMETERS[0]["values"]:
        for cap in PARAMETERS[1]["values"]:
            cell = {m: _cell(con, decision, ground, floor, cap, m, cache)
                    for m in PARAMETERS[2]["values"]}
            mip, greedy = cell["mip"], cell["greedy"]
            if (mip["status"] in ("optimal", "limit")
                    and mip["summary"]["net_gain_try"]
                    < greedy["summary"]["net_gain_try"] - CONSERVATION_TOLERANCE_TRY):
                raise RuntimeError(
                    f"{floor}|{cap}: the MIP's ({mip['status']}) net gain "
                    f"{mip['summary']['net_gain_try']:,.2f} TRY is below greedy's "
                    f"{greedy['summary']['net_gain_try']:,.2f} TRY; conservation broken")
            for method, result in cell.items():
                results[f"{floor}|{cap}|{method}"] = result
    return {"version": _version(), "parameters": PARAMETERS, "results": results}


def dead_steps(results: dict, parameters: list[dict]) -> list[str]:
    """Steps where two neighbouring values of a dial give the same `option_count` and
    `net_gain_try` in EVERY combination of the OTHER dials (method MIP): a reader who
    clicks that step sees nothing change. An empty list = no dead step. A missing
    cell does not count the step as dead."""
    dials = [i for i, p in enumerate(parameters) if p["name"] != "method"]

    def signature(combination: dict) -> tuple | None:
        key = "|".join(str(combination[p["name"]]) for p in parameters)
        summary = results.get(key, {}).get("summary")
        return None if summary is None else (summary["option_count"], summary["net_gain_try"])

    dead = []
    for i in dials:
        dial = parameters[i]
        others = [parameters[j] for j in dials if j != i]
        for a, b in zip(dial["values"], dial["values"][1:]):
            same = True
            for values in product(*[d["values"] for d in others]):
                fixed = {"method": "mip", **{d["name"]: v for d, v in zip(others, values)}}
                sa, sb = signature({**fixed, dial["name"]: a}), signature({**fixed, dial["name"]: b})
                if sa is None or sa != sb:
                    same = False
                    break
            if same:
                dead.append(f"{dial['name']}: {a} → {b}")
    return dead


def sweep(con, decision: date, loss: pd.DataFrame, floor_values, cap_values,
          cache: Path | None = None) -> pd.DataFrame:
    """MIP rows over the (donor floor, receiver cap) grid: for choosing the value set if
    a dead step appears (ruling R2). The report's DEMO DIALS section calls the same
    function."""
    ground = measurement_ground(con, decision, loss)
    rows = []
    for floor, cap in product(floor_values, cap_values):
        s = _cell(con, decision, ground, floor, cap, "mip", cache)
        rows.append({
            "donor_floor": floor,
            "receiver_cap": cap,
            "option_count": s["summary"]["option_count"],
            "net_gain_try": s["summary"]["net_gain_try"],
            "lost_sales_captured_pct": s["summary"]["lost_sales_captured_pct"],
            "status": s["status"],
            "gap_pct": s.get("gap_pct"),
        })
    return pd.DataFrame(rows)


def write(content: dict, path: Path) -> None:
    text = json.dumps(content, ensure_ascii=False, indent=1)
    size = len(text.encode("utf-8"))
    if size >= 500 * 1024:
        raise ValueError(f"The scenario file exceeds its budget: {size} bytes ≥ 500 KB (site spec §7)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    con = data.connect()
    decision = data.decision_date(con)
    loss = prep.read_loss(OUTPUT, con, decision, MEASURE_WEEKS)
    content = build(con, decision, loss, cache=CACHE)
    dead = dead_steps(content["results"], content["parameters"])
    if dead:
        raise SystemExit("There is a dead step; the file was not written (change the value set "
                         "with `sweep`):\n  " + "\n  ".join(dead))
    write(content, TARGET)
    print(f"written: {TARGET}")
