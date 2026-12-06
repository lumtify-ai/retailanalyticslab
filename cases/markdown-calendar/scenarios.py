"""The demo dial's scenarios (run by hand; not part of the build).

    cd cases\\markdown-calendar
    set PYTHONIOENCODING=utf-8 && ..\\..\\.venv\\Scripts\\python scenarios.py            # site/src/data/scenarios/markdown-calendar.json
    set PYTHONIOENCODING=utf-8 && ..\\..\\.venv\\Scripts\\python scenarios.py --small    # output/small/markdown-calendar.json (development)

The dial has two axes (spec §8): `arm` (six arms run on path 0: lumoda, uniform, rule, opt_trap,
opt_calendar, opt) × `season` (summer, winter, both) = 18 combinations; the key is `"<arm>|<season>"`. The
season values are not season codes (`summer`, `winter`, `total`): a value stands in the page's HTML as a
radio button's value and the page shows no season code (spec §0); the labels are relative to the season of
the year. A combination is a measured path 0 run (`output/game.json`): in a season `<arm>_<season code>`
(for Lumoda that season of the `lumoda` record), over both seasons `totals["0"][arm]` (the union of the two
runs' option tables). No twins (`twins` empty).

**From the outputs only.** It runs no simulation and reads no data; if `game.json` is missing or a
combination's run is not measured, `RuntimeError`.

Under rule B the site's file is not written from an English run but translated from the Turkish run's file
(`site_demo.py`); this module stays the code that writes the dial from an English run, and gives the names,
labels and rounding the translation must match.

Cards (`CARDS`, spec §8): `contribution_gap_mtry` the season-contribution gap to Lumoda (million TRY; the
two-decimal levels' gap rounded once: `report.diff1`), `dead_stock_k` dead stock (thousand units),
`markdown_mtry` markdown TRY (million TRY), `fp_str` (full-price STR; the demo key is separate from Initial
allocation's `full_price_str` card, which prints a whole number) and `end_str` (percent). Every card one
decimal: money and percentages the two-decimal value rounded half up once (the report prints two decimals;
one rounding rule); dead stock once from whole units (the report prints units).

`version` is a digest of the content (no date, no commit): two builds from the same input are byte for
byte the same.
"""

import argparse
import hashlib
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
SERIES = "markdown-calendar"
TARGET = ROOT.parents[1] / "site" / "src" / "data" / "scenarios" / f"{SERIES}.json"
SMALL_TARGET = OUTPUT / "small" / f"{SERIES}.json"
BUDGET = 500 * 1024

ARMS = ("lumoda", "uniform", "rule", "opt_trap", "opt_calendar", "opt")
SEASONS = {"summer": "SS25", "winter": "AW24", "total": None}
LUMODA = "lumoda"

PARAMETERS = [
    {"name": "arm", "label": "Decision rule", "values": list(ARMS),
     "value_labels": {"lumoda": "Lumoda's rule", "uniform": "the same markdown for all", "rule": "coverage rule",
                      "opt_trap": "optimisation, wrong elasticity", "opt_calendar": "optimisation, tied to the calendar",
                      "opt": "optimisation, free"}},
    {"name": "season", "label": "Season", "values": list(SEASONS),
     "value_labels": {"summer": "summer season", "winter": "winter season", "total": "both seasons"}},
]

# card → (game.json metric, divisor)
CARDS = {"contribution_gap_mtry": ("contribution", 1e6), "dead_stock_k": ("dead_stock_units", 1e3),
         "markdown_mtry": ("markdown_try", 1e6), "fp_str": ("full_price_str", 1.0), "end_str": ("end_str", 1.0)}


def key(arm: str, season: str) -> str:
    return f"{arm}|{season}"


def _round(x: float, digits: int) -> Decimal:
    return Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)


def round1(value: float) -> float:
    """To two decimals, then once to one decimal, half up (`report.one_decimal(report.rnd(x, 2))`)."""
    return float(_round(value, 2).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def diff1(a: float, b: float) -> float:
    """b − a, one decimal: the gap of the two-decimal levels rounded once (`report.diff1`)."""
    two = (_round(b, 2) - _round(a, 2)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return float(two.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _read(path: Path, command: str) -> dict:
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(f"no {path}: first `{command}`")
    return json.loads(path.read_text(encoding="utf-8"))


def run_name(arm: str, season_code: str) -> str:
    return LUMODA if arm == LUMODA else f"{arm}_{season_code}"


def metrics(game_record: dict, arm: str, season: str) -> tuple[dict, list[str]]:
    """(the combination's metrics, the source runs): in a season the run's (for Lumoda the season's)
    metrics, over both seasons `totals["0"][arm]`."""
    runs = game_record.get("runs") or {}
    code = SEASONS[season]
    if code is None:
        t = ((game_record.get("totals") or {}).get("0") or {}).get(arm)
        if t is None or "metrics" not in t:
            raise RuntimeError(f"{arm}|{season}: no path 0 total in game.json (first python -m markdown_calendar.game grid)")
        return t["metrics"], list(t.get("runs") or [])
    name = run_name(arm, code)
    e = runs.get(name)
    if e is None or "metrics" not in e:
        raise RuntimeError(f"{arm}|{season}: no measured {name} run in game.json (first python -m markdown_calendar.game grid)")
    o = e["metrics"][code] if arm == LUMODA else e["metrics"]
    return o, [name]


def summary(o: dict, lumoda: dict) -> dict:
    out = {}
    for card, (field, divisor) in CARDS.items():
        if card == "contribution_gap_mtry":
            out[card] = diff1(lumoda[field] / divisor, o[field] / divisor)
        elif card == "dead_stock_k":
            out[card] = float(_round(o[field] / divisor, 1))          # the report prints dead stock in whole units: one rounding
        else:
            out[card] = round1(o[field] / divisor)
    return out


def results(game_record: dict) -> dict:
    """`{"<arm>|<season>": {"summary": {...}, "rows": [{"run": ...}]}}`, in `PARAMETERS` order."""
    out = {}
    for arm in ARMS:
        for season in SEASONS:
            o, sources = metrics(game_record, arm, season)
            lu, _ = metrics(game_record, LUMODA, season)
            out[key(arm, season)] = {"summary": summary(o, lu), "rows": [{"run": k} for k in sources]}
    return out


def _version(body: dict) -> str:
    m = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(m.encode("utf-8")).hexdigest()[:12]


def build(game_record: dict | None = None) -> dict:
    """The demo file's content: `{version, parameters, twins, results}`."""
    game_record = _read(OUTPUT / "game.json", "python -m markdown_calendar.game grid") if game_record is None else game_record
    body = {"parameters": PARAMETERS, "twins": {}, "results": results(game_record)}
    return {"version": _version(body), **body}


def text(content: dict) -> str:
    """The JSON text; `ValueError` if it exceeds the budget (`BUDGET`, spec §8)."""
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
        print(f"written: {write(build(_read(OUTPUT / 'small' / 'game.json', 'game grid --scale SMALL')), SMALL_TARGET)}")
    else:
        o = _read(OUTPUT / "game.json", "python -m markdown_calendar.game grid")
        if o.get("scale") != "full":
            raise RuntimeError(f"output/game.json is at scale {o.get('scale')}; the site file is written from FULL only")
        print(f"written: {write(build(o))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
