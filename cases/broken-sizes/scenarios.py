"""The demo dial's scenarios (run by hand; not part of the build; the 5th article of the Transfer series).

    cd cases\\broken-sizes
    set PYTHONIOENCODING=utf-8 && ..\\..\\.venv\\Scripts\\python scenarios.py            # site/src/data/scenarios/broken-size-transfer.json
    set PYTHONIOENCODING=utf-8 && ..\\..\\.venv\\Scripts\\python scenarios.py --small    # output/small/broken-size-transfer.json (development)

The dial has three axes (spec §0/16): `arm` (path 0's three arms: rule, opt_set, opt) × `cost_package` (the
cost package: low, medium, high) × `season` (winter, summer, both seasons) = 27 combinations; the key is
`"<arm>|<cost_package>|<season>"` (the parameter order). The season values are not season codes (`winter`
AW24, `summer` SS25, `total`): the page shows no season code. A combination is path 0's measured runs
(`output/game.json` `runs["<arm>_<season code>"]["measurement"]`, gaps to Lumoda); over both seasons the sum of
the two runs. No twins.

**From the outputs only.** It runs no simulation and reads no data; if `game.json` is missing or a
combination's run is not measured valid, `RuntimeError`.

Under rule B the site's file is not written from an English run but translated from the Turkish run's file
(`site_demo.py`); this module stays the code that writes the dial from an English run, and gives the names,
labels and rounding the translation must match.

Cards (`CARDS`; every number is in `report.py`'s PATH 0):
- `net_gap_mtry` the net result (million TRY): the revenue gap (season scope, decision → exit + 84) − the
  transfer cost (by package); the two-decimal value (over both seasons the total's two decimals) rounded half up
  once, one decimal.
- `broken_size_gap` the gap in broken sizes on the last Monday before the markdown day, across the season's
  whole Collection stock (arm − Lumoda; units, independent of the package).
- `received_sold_pct` the sell-through by the field measure, to the exit: Σ min(the receiver cell's sales from
  arrival to exit, received) ÷ Σ received (percent, one decimal: the two-decimal value rounded once).
- `incremental_sales_pct` the true effect: the net sales gap of the transferred options across every store and
  channel (decision → exit + 84) ÷ units moved (percent, one decimal).

`version` is a digest of the content (no date, no commit): two builds from the same input are byte for byte the
same.
"""

import argparse
import hashlib
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
SERIES = "broken-size-transfer"
TARGET = ROOT.parents[1] / "site" / "src" / "data" / "scenarios" / f"{SERIES}.json"
SMALL_TARGET = OUTPUT / "small" / f"{SERIES}.json"
BUDGET = 500 * 1024

ARMS = ("rule", "opt_set", "opt")
PACKAGES = ("low", "medium", "high")
SEASONS = {"winter": "AW24", "summer": "SS25", "total": None}
CARDS = ("net_gap_mtry", "broken_size_gap", "received_sold_pct", "incremental_sales_pct")

PARAMETERS = [
    {"name": "arm", "label": "Decision rule", "values": list(ARMS),
     "value_labels": {"rule": "the expert's rule", "opt_set": "optimisation, sets completed",
                      "opt": "optimisation, free"}},
    {"name": "cost_package", "label": "Transfer cost", "values": list(PACKAGES),
     "value_labels": {"low": "low cost", "medium": "medium cost", "high": "high cost"}},
    {"name": "season", "label": "Season", "values": list(SEASONS),
     "value_labels": {"winter": "winter season", "summer": "summer season", "total": "both seasons"}},
]


def key(arm: str, package: str, season: str) -> str:
    return f"{arm}|{package}|{season}"


def _round(x: float, digits: int) -> Decimal:
    return Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)


def round1(value: float) -> float:
    """To two decimals, then once to one decimal, half up (`report.one_decimal(report.rnd(x, 2))`)."""
    return float(_round(value, 2).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _read(path: Path, command: str) -> dict:
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(f"no {path}: first `{command}`")
    return json.loads(path.read_text(encoding="utf-8"))


def run_name(arm: str, season_code: str) -> str:
    return f"{arm}_{season_code}"


def measurements(game_record: dict, arm: str, season: str) -> list[tuple[str, dict]]:
    """The combination's (run name, measurement) list: one run in a season, two over both seasons (AW24, SS25
    order)."""
    codes = [SEASONS[season]] if SEASONS[season] else [k for k in SEASONS.values() if k]
    out = []
    for z in codes:
        name = run_name(arm, z)
        e = (game_record.get("runs") or {}).get(name)
        if e is None or e.get("valid") is not True or e.get("measurement") is None:
            raise RuntimeError(f"{arm}|{season}: no valid measured {name} run in game.json "
                               "(first python -m broken_sizes.game grid and measure)")
        out.append((name, e["measurement"]))
    return out


def raw(oo: list[dict], package: str) -> dict:
    """The cards' unrounded values (module note): net TRY, broken-size gap, the two sell-through rates (0–1)."""
    received = sum(o["sell_through"]["received_units"] for o in oo)
    moved = sum(o["plan"]["units"] for o in oo)
    return {"net_try": sum(o["money"]["net"][package] for o in oo),
            "broken_size_gap": sum(o["broken_sizes"]["before_markdown"]["scopes"]["all"]["difference"]["broken_sizes"]
                                   for o in oo),
            "received_sold": sum(o["sell_through"]["sold_to_exit"] for o in oo) / received if received else None,
            "incremental_sales": (sum(o["sell_through"]["effect_units"]["total"] for o in oo) / moved
                                  if moved else None)}


def summary(oo: list[dict], package: str) -> dict:
    h = raw(oo, package)
    return {"net_gap_mtry": round1(h["net_try"] / 1e6),
            "broken_size_gap": int(h["broken_size_gap"]),
            "received_sold_pct": None if h["received_sold"] is None else round1(100 * h["received_sold"]),
            "incremental_sales_pct": None if h["incremental_sales"] is None else round1(100 * h["incremental_sales"])}


def results(game_record: dict) -> dict:
    """`{"<arm>|<cost_package>|<season>": {"summary": {...}, "rows": [{"run": ...}]}}`, in `PARAMETERS` order."""
    out = {}
    for arm in ARMS:
        for package in PACKAGES:
            for season in SEASONS:
                record = measurements(game_record, arm, season)
                out[key(arm, package, season)] = {"summary": summary([o for _, o in record], package),
                                                  "rows": [{"run": name} for name, _ in record]}
    return out


def _version(body: dict) -> str:
    m = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(m.encode("utf-8")).hexdigest()[:12]


def build(game_record: dict | None = None) -> dict:
    """The demo file's content: `{version, parameters, twins, results}`."""
    game_record = (_read(OUTPUT / "game.json", "python -m broken_sizes.game measure") if game_record is None
                   else game_record)
    body = {"parameters": PARAMETERS, "twins": {}, "results": results(game_record)}
    return {"version": _version(body), **body}


def text(content: dict) -> str:
    """The JSON text; `ValueError` if it exceeds the budget (`BUDGET`)."""
    m = json.dumps(content, ensure_ascii=False, indent=1)
    if len(m.encode("utf-8")) >= BUDGET:
        raise ValueError(f"the scenario file exceeds the budget: {len(m.encode('utf-8'))} bytes ≥ {BUDGET}")
    return m


def write(content: dict, path: Path = TARGET) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text(content) + "\n", encoding="utf-8", newline="\n")
    return path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="scenarios.py", description=__doc__.splitlines()[0])
    p.add_argument("--small", action="store_true", help="the SMALL scale's game.json → output/small/ (development)")
    a = p.parse_args(argv)
    if a.small:
        o = _read(OUTPUT / "small" / "game.json", "python -m broken_sizes.game measure --scale SMALL")
        print(f"written: {write(build(o), SMALL_TARGET)}")
    else:
        o = _read(OUTPUT / "game.json", "python -m broken_sizes.game measure")
        if o.get("scale") != "full":
            raise RuntimeError(f"output/game.json is at scale {o.get('scale')}; the site file is written from FULL only")
        print(f"written: {write(build(o))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
