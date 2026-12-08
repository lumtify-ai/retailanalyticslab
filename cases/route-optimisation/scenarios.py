"""Demo scenarios from this edition's own run (run by hand; not part of the build).

    cd cases\\route-optimisation
    ..\\..\\.venv\\Scripts\\python scenarios.py   # site/src/data/scenarios/route-optimisation.json

Under rule B (CLAUDE.md "Source of truth") the site's demo is **not** written from here: `site_demo.py` translates
the Turkish run's file, number for number. This file is the port of the Turkish `senaryolar.py`, kept for the day
the owner decides on an English full run; it writes the same file, in the same form as `site_demo.py` (the names
of glossary/library.tsv kinds `ro_scenario`, `ro_value`, `measure`), so either source fits the site.

One parameter, the arm that builds the plan (R36): Lumoda (K0), the headline arm K2 and K5. The trips of one Monday
(`DEMO_MONDAY`, path 0); the day does not show on the page, its rule and the day itself are in the report's
PARAMETERS and DEMO sections.

**From the run only.** The input is the `demo` field of `output/run.json` (`runner.demo`, the `measure` block); the
file is read with the freshness keys as the report reads it (`report.read`: if old, exit 1). This file reads no
data and runs no arm.

The cards (`CARDS`, in this order) are the numbers of the report's DEMO rows, with the same rounding
(`report.rnd`): trips, hired trips, transport cost (TRY k, one decimal), pallet fill (per cent, one decimal; R37:
on every trip the binding dimension is pallets, volume fill would show the trucks emptier than they are),
part-load deliveries, late deliveries.

Every result also carries a `map` (the site draws it as SVG at build time): the DC and every store ([longitude,
latitude], three decimals), one line per trip (from the DC, its stops in order; the return is not drawn), the
hired flag, and the stores goods go to by a part-load carrier.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import report

ROOT = Path(__file__).resolve().parent
TARGET = ROOT.parents[1] / "site" / "src" / "data" / "scenarios" / "route-optimisation.json"
BUDGET = 500 * 1024

# demo value → arm (runner.DEMO_ARMS)
ARMS = {"lumoda": "K0", "k2": "K2", "k5": "K5"}

PARAMETERS = [
    {"name": "arm", "label": "Plan built by", "values": list(ARMS),
     "value_labels": {"lumoda": "Lumoda's plan", "k2": "Window method", "k5": "Local search"}},
]

CARDS = ("trips", "hired_trips", "transport_ktry", "pallet_fill_pct", "part_load_deliveries", "late_deliveries")


def summary(o: dict) -> dict:
    """The cards from a measurement summary (in `CARDS` order), with the rounding of the report's DEMO row."""
    return {"trips": int(o["trips"]), "hired_trips": int(o["hired_trips"]),
            "transport_ktry": report.rnd(o["cost_try"] / 1000, 1), "pallet_fill_pct": report.rnd(o["fill_pallets"] * 100, 1),
            "part_load_deliveries": int(o["part_load_deliveries"]), "late_deliveries": int(o["late"])}


def _point(lon_lat: list[float]) -> list[float]:
    return [round(float(lon_lat[0]), 3), round(float(lon_lat[1]), 3)]


def map_(location: dict, arm: dict) -> dict:
    dc = _point(location["dc"])
    stores = {m: _point(p) for m, p in location["stores"].items()}
    return {"dc": dc, "stores": [stores[m] for m in sorted(stores)],
            "trips": [{"type": sf["vehicle_type"], "hired": bool(sf["is_hired"]),
                       "points": [dc, *(stores[m] for m in sf["stores"])]} for sf in arm["trips"]],
            "part_load": [stores[m] for m in arm["part_load_stores"]]}


def results(demo: dict) -> dict:
    """`{arm: {summary, rows: [], map}}`; if the number of trips is not the measurement's, `RuntimeError`."""
    d = {}
    for value, name in ARMS.items():
        x = demo["arms"].get(name)
        if x is None:
            raise RuntimeError(f"{name}: not in run.json's demo field (first: python -m route_optimisation.runner "
                               "measure)")
        if len(x["trips"]) != int(x["summary"]["trips"]):
            raise RuntimeError(f"{name}: {len(x['trips'])} trips drawn, {x['summary']['trips']} in the measurement")
        d[value] = {"summary": summary(x["summary"]), "rows": [], "map": map_(demo["location"], x)}
    return d


# The map's notes (the site prints them under the map). No day is given: the report's DEMO reason, the day on which
# Lumoda's TRY is the median of the headline Mondays. The same sentences as `site_demo.NOTES`.
ORDINARY_SENTENCE = "The cards and the map show the trips of an ordinary Monday."
K2_SENTENCE = ("The window method keeps Lumoda's trips: the same vehicles go to the same stores; what changes is the "
               "departure time and the order of stops within a trip. So its map looks very like Lumoda's; the "
               "difference is in the cards.")


def _trip_set(m: dict) -> list:
    """The trips, regardless of stop order: (vehicle type, hired, the stops' points sorted)."""
    return sorted((sf["type"], sf["hired"], sorted(sf["points"][1:])) for sf in m["trips"])


def notes(result: dict) -> list[str]:
    """The K2 sentence is printed only if K2's trips, apart from the stop order (vehicle type, hired flag, stops),
    are Lumoda's."""
    sentences = [ORDINARY_SENTENCE]
    if _trip_set(result["k2"]["map"]) == _trip_set(result["lumoda"]["map"]):
        sentences.append(K2_SENTENCE)
    return sentences


def _version() -> str:
    """The code's version: HEAD's short hash (no date: two builds on the same commit are byte for byte equal)."""
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=ROOT).stdout.strip()
    except Exception:  # noqa: BLE001 — without git, local
        return "local"


def build(demo: dict, version: str | None = None) -> dict:
    """The demo file's content: `{version, parameters, notes, results}` (`demo`: run.json's `demo` field)."""
    r = results(demo)
    return {"version": version if version is not None else _version(), "parameters": PARAMETERS,
            "notes": notes(r), "results": r}


def text(content: dict) -> str:
    """The JSON text; over the budget (`BUDGET`) a `ValueError`."""
    t = json.dumps(content, ensure_ascii=False, indent=1)
    if len(t.encode("utf-8")) >= BUDGET:
        raise ValueError(f"the scenario file exceeds the budget: {len(t.encode('utf-8'))} bytes ≥ {BUDGET}")
    return t


def write(content: dict, path: Path = TARGET) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text(content) + "\n", encoding="utf-8", newline="\n")
    return path


def main() -> int:
    try:
        k = report.read(report.RUN)
    except report.Missing as e:
        print(f"Missing: {e}", file=sys.stderr)
        return 1
    print(f"written: {write(build(k['demo']))}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
