"""The demo dial's scenarios (run by hand; not part of the build).

    ..\\..\\.venv\\Scripts\\python scenarios.py      # site/src/data/scenarios/warehouse-to-store.json

The dial has three axes: the DC buy (40% / 70% / 100% of the demand forecast) × the need
calculation (rule / LightGBM + floor / LightGBM only) × the loose picking cap
(unconstrained / loose ×1.6 / tight ×0.6) = 27 combinations; the runs are the game grid's
demo block (`warehouse_to_store.game.GRID["demo"]`, Ruling R28): path 0, the safety stock
family and the pack rule calibration chose.

**From the cache only.** The values are read from the measured records in
`output/game.json`; each record's run must sit in
`output/runs/<name>_<key[:20]>/meta.json` with the same key (otherwise `RuntimeError`:
first the grid). This file neither imports nor runs the engine.

A broken pair alone misleads (an empty shelf does not count as broken); the dial shows the
broken share of the stocked pairs (`broken_pair_share_pct`). The values are rounded:
percentages and days to one decimal, units and TRY to whole numbers (the report's DEMO
section prints with the same rounding).

The demo's measure names are the site's (`site/src/components/Demo.astro`, `LABELS`): the
run metric `store_stock_end` is the measure `closing_store_stock` (`SUMMARY_METRICS`).
"""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
CACHE = OUTPUT / "runs"
TARGET = ROOT.parents[1] / "site" / "src" / "data" / "scenarios" / "warehouse-to-store.json"
BUDGET = 500 * 1024

BUY_LEVELS = (40, 70, 100)
METHODS = ("rule", "forecast_floor", "forecast")
CAPS = ("unconstrained", "loose", "tight")

PARAMETERS = [
    {"name": "buy_level", "label": "DC buy (% of the demand forecast)", "values": list(BUY_LEVELS),
     "value_labels": {str(a): f"{a}%" for a in BUY_LEVELS}},
    {"name": "method", "label": "Need calculation", "values": list(METHODS),
     "value_labels": {"rule": "rule-based", "forecast_floor": "LightGBM + rule floor",
                      "forecast": "LightGBM only"}},
    {"name": "cap", "label": "Loose picking cap", "values": list(CAPS),
     "value_labels": {"unconstrained": "unconstrained", "loose": "loose", "tight": "tight"}},
]

# demo measure → (the run metric it is read from, decimals for rounding)
SUMMARY_METRICS = {"availability": ("availability", 1), "lost_sales_rate": ("lost_sales_rate", 1),
                   "days_to_sale": ("days_to_sale", 1), "closing_store_stock": ("store_stock_end", 0),
                   "picking_cost_try": ("picking_cost_try", 0),
                   "broken_pair_share_pct": ("broken_pair_share_pct", 1)}


def run_name(buy: int, method: str, cap: str) -> str:
    """The run's name in the demo block (`game._demo`): `demo_<method>_a<buy:03d>_<cap>`."""
    return f"demo_{method}_a{buy:03d}_{cap}"


def key(buy: int, method: str, cap: str) -> str:
    return f"{buy}|{method}|{cap}"


def round_to(value: float, digits: int):
    return round(float(value), digits) if digits else int(round(float(value)))


def _in_cache(name: str, run_key: str, cache: Path) -> bool:
    meta = Path(cache) / f"{name}_{run_key[:20]}" / "meta.json"
    return meta.is_file() and json.loads(meta.read_text(encoding="utf-8")).get("key") == run_key


def results(game: dict, cache: Path = CACHE) -> dict:
    """`{"<buy>|<method>|<cap>": {"summary": {...}, "rows": []}}`, in `PARAMETERS` order."""
    runs = game["runs"]
    out = {}
    for a in BUY_LEVELS:
        for m in METHODS:
            for c in CAPS:
                name = run_name(a, m, c)
                e = runs.get(name)
                if e is None:
                    raise RuntimeError(f"{name} is not in game.json: first "
                                       "`python -m warehouse_to_store.game grid --block demo`")
                if not _in_cache(name, e["key"], cache):
                    raise RuntimeError(f"{name}: the run is not in the cache or its key differs ({cache}); "
                                       "first the grid")
                o = e["metrics"]
                out[key(a, m, c)] = {"summary": {s: round_to(o[metric], d)
                                                 for s, (metric, d) in SUMMARY_METRICS.items()},
                                     "rows": []}
    return out


def _version() -> str:
    """The code's version: HEAD's short hash (no date: two builds on one commit are byte for
    byte the same)."""
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=ROOT).stdout.strip()
    except Exception:  # noqa: BLE001 — local without git
        return "local"


def build(game: dict | None = None, cache: Path = CACHE, version: str | None = None) -> dict:
    """The demo file's content: `{version, parameters, results}` (from the cache only)."""
    if game is None:
        game = json.loads((OUTPUT / "game.json").read_text(encoding="utf-8"))
    return {"version": version if version is not None else _version(), "parameters": PARAMETERS,
            "results": results(game, cache)}


def text(content: dict) -> str:
    """The JSON text; `ValueError` if it exceeds the budget (`BUDGET`; site spec §7)."""
    m = json.dumps(content, ensure_ascii=False, indent=1)
    if len(m.encode("utf-8")) >= BUDGET:
        raise ValueError(f"the scenario file exceeds the budget: {len(m.encode('utf-8'))} bytes ≥ {BUDGET}")
    return m


def write(content: dict, path: Path = TARGET) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text(content) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    print(f"written: {write(build())}")
