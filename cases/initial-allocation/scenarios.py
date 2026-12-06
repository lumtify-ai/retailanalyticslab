"""The demo dial's scenarios (run by hand; not part of the build).

    ..\\..\\.venv\\Scripts\\python scenarios.py      # site/src/data/scenarios/initial-allocation.json

The dial has two axes: the share source of the initial allocation (Lumoda's plan share /
equal / the store's past share (the lookalike arm, R25) / LightGBM) × the share held back
in the DC (0% / 15% / 30% of the shippable upper bound U; spec §0/9) = 12 combinations.
The runs are the game grid's (spec §4.5 demo block): path 0, replenishment, RPT and
markdown Lumoda's reactive decisions, lookalike and forecast uncapped (the same goods;
Ruling R43). Which combination is which run is in the `demo` field of `output/game.json`
(`game.demo_map`: Lumoda 0% = `lumoda`, Lumoda 15% / 30% = `hold_lumoda_t15` / `_t30`, the
other 0%s the share block, 15% / 30% the demo block or the same run of the hold axis;
forecast 15% / 30% = `hold_best_t15` / `_t30`).

**From the cache only.** The values are read from the measured records in
`output/game.json`; each record's run must sit in
`output/runs/<name>_<key[:20]>/meta.json` with the same key (for an alias, `same_as` the
base's folder; otherwise `RuntimeError`: first the grid). This file neither imports nor runs
the engine.

The result cards (`SUMMARY_METRICS`, spec §8): season availability, full-price STR, left
at the end of the season (as a percentage of initial buy + RPT), lost sales rate, the
correction load (the replenishment units of the game options). Percentages to one decimal,
units to whole numbers (the report's DEMO section prints with the same rounding).

The demo's measure names are the site's (`site/src/components/Demo.astro`, `LABELS`): the
run metric `season_end_leftover_pct` is the measure `end_of_season_left_pct`
(`SUMMARY_METRICS`).
"""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
CACHE = OUTPUT / "runs"
TARGET = ROOT.parents[1] / "site" / "src" / "data" / "scenarios" / "initial-allocation.json"
BUDGET = 500 * 1024

SHARES = ("lumoda", "equal", "lookalike", "forecast")
HOLDS = (0, 15, 30)

PARAMETERS = [
    {"name": "share", "label": "Share source of the initial allocation", "values": list(SHARES),
     "value_labels": {"lumoda": "plan share (Lumoda)", "equal": "equal for every store",
                      "lookalike": "the store's past share", "forecast": "LightGBM forecast"}},
    {"name": "hold", "label": "Share held back in the warehouse", "values": list(HOLDS),
     "value_labels": {str(t): f"{t}%" for t in HOLDS}},
]

# demo measure → (the run metric it is read from, decimals for rounding)
SUMMARY_METRICS = {"availability": ("availability", 1), "full_price_str": ("full_price_str", 1),
                   "end_of_season_left_pct": ("season_end_leftover_pct", 1),
                   "lost_sales_rate": ("lost_sales_rate", 1),
                   "replenishment_units": ("replenishment_units", 0)}


def key(share: str, hold: int) -> str:
    return f"{share}|{hold}"


def map_key(hold: int) -> str:
    """The hold key of `game.demo_map` (`f"{t:g}"`, t a ratio): 0 → "0", 15 → "0.15"."""
    return f"{hold / 100:g}"


def round_to(value: float, digits: int):
    return round(float(value), digits) if digits else int(round(float(value)))


def _in_cache(name: str, run_key: str, cache: Path) -> bool:
    meta = Path(cache) / f"{name}_{run_key[:20]}" / "meta.json"
    return meta.is_file() and json.loads(meta.read_text(encoding="utf-8")).get("key") == run_key


def run_name(game: dict, share: str, hold: int) -> str:
    """The combination's run name (from the `demo` map of `game.json`); `RuntimeError` if
    there is none."""
    name = (game.get("demo") or {}).get(share, {}).get(map_key(hold))
    if not name:
        raise RuntimeError(f"{key(share, hold)}: no run in the demo map of game.json "
                           "(first the grid: python -m initial_allocation.game)")
    return name


def results(game: dict, cache: Path = CACHE) -> dict:
    """`{"<share>|<hold>": {"summary": {...}, "rows": []}}`, in `PARAMETERS` order."""
    runs = game["runs"]
    out = {}
    for p in SHARES:
        for t in HOLDS:
            name = run_name(game, p, t)
            e = runs.get(name)
            if e is None:
                raise RuntimeError(f"{name} is not in game.json: first `python -m initial_allocation.game`")
            folder_name = e.get("same_as", name)
            if not _in_cache(folder_name, e["key"], cache):
                raise RuntimeError(f"{name}: the run is not in the cache or its key differs ({cache}); "
                                   "first the grid")
            o = e["metrics"]
            out[key(p, t)] = {"summary": {m: round_to(o[metric], d) for m, (metric, d) in SUMMARY_METRICS.items()},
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
    """The JSON text; `ValueError` if it exceeds the budget (`BUDGET`; spec §8)."""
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
