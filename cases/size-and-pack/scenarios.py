"""The demo dial's scenarios (run by hand; not part of the build).

    cd cases\\size-and-pack
    ..\\..\\.venv\\Scripts\\python scenarios.py   # site/src/data/scenarios/size-and-pack.json

The dial has two axes (spec §8): the number of pack types K {1, 2, 3, 4, store-specific} × the
pack size {7, 12} = 10 combinations. A combination is a measured run of path 0
(`output/game.json`); a combination that was not run takes the run of the smaller K whose design
gives the same patterns and assignment in the run-free K curve (`output/analysis.json`,
`k_curve`; `equivalent_k`: e.g. the 7-unit K = 3, 4 and store-specific are P2, the 12-unit K = 4
and store-specific are P3; Ruling R10); which combination is the twin of which is in the file's
`twins` field. The 12-unit K = 2 is a run of its own (`p2_12`, Ruling R21). A combination with
neither a run nor a twin is left out of the file (`missing`; it would be a dead choice in the
interface, and the report's conservation check rejects it). The labels speak of a "pack" (the
Turkish site's "koli", Ruling R25, R29).

**Outputs only.** This file runs no simulation and reads no data; if `game.json` or
`analysis.json` is missing, or a combination's run has not been measured, `RuntimeError`.

The result cards (`SUMMARY_METRICS`, spec §0/12 and §8, Ruling R19): first-4-weeks availability,
first-4-weeks lost sales from missing sizes, first-4-weeks broken size sets (the share of stocked
pairs with a core size empty), gross profit (season). Percentages with one decimal: the
two-decimal value rounded once, half up (the report's ARMS section prints two decimals; one
rounding rule), gross profit in whole TRY. `rows`: the combination's patterns and the number of
stores each pattern goes to (most first), the run's name (`run`) and, for a twin, the twin's K
(`same`).

`version` is a digest of the content (no date, no commit): two builds from the same input are
byte for byte the same.

Under rule B (CLAUDE.md) the English edition makes no full run of this case: the site's file is
the Turkish run's, translated through the glossary by `site_demos.py`. This module stays the
definition of the file (and the report's check of it) for a run made in this repository.
"""

import hashlib
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
GAME = OUTPUT / "game.json"
ANALYSIS = OUTPUT / "analysis.json"
SERIES = "size-and-pack"            # the site series' slug (glossary/site.tsv)
TARGET = ROOT.parents[1] / "site" / "src" / "data" / "scenarios" / f"{SERIES}.json"
BUDGET = 500 * 1024

PACK_TYPES = (1, 2, 3, 4, "store")
PACK_SIZES = (7, 12)
# the designed main arms of path 0 (game.ARMS; p2_raw is an ablation and stays out of the demo):
# (K, pack size) → arm
ARMS = {(1, 7): "p1", (2, 7): "p2", (1, 12): "p1_12", (2, 12): "p2_12", (3, 12): "p3_12", ("store", 12): "pm_12"}

PARAMETERS = [
    {"name": "pack_types", "label": "Number of pack types", "values": list(PACK_TYPES),
     "value_labels": {"1": "1 pack type", "2": "2 pack types", "3": "3 pack types", "4": "4 pack types",
                      "store": "Store-specific pack"}},
    {"name": "pack_size", "label": "Pack size", "values": list(PACK_SIZES),
     "value_labels": {str(a): f"{a}-unit pack" for a in PACK_SIZES}},
]

# card → (game.json metric, decimals)
SUMMARY_METRICS = {"availability_first4": ("availability_first4", 1),
                   "size_loss_share_first4": ("size_loss_share_first4", 1),
                   "broken_pair_share_pct_first4": ("broken_pair_share_pct_first4", 1),
                   "gross_profit_try": ("gross_profit_try", 0)}


def key(K, units: int) -> str:
    return f"{K}|{units}"


def round_value(value: float, decimals: int):
    """A percentage (decimals 1): to two decimals, then once to one decimal, half up
    (`report.one_decimal(report.rnd(x, 2))`, the same value as the report's ARMS / DEMO
    sections); a whole number: half up."""
    d = Decimal(repr(float(value)))
    if decimals == 0:
        return int(d.quantize(Decimal(1), rounding=ROUND_HALF_UP))
    two = d.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return float(two.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP))


def _read(path: Path, command: str) -> dict:
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(f"{path} does not exist: run `{command}` first")
    return json.loads(path.read_text(encoding="utf-8"))


def equivalent_k(k_curve: list[dict], K, units: int):
    """The smallest K whose design gives the same patterns and assignment as (units, K): the K
    curve's `same` chain (each row points at the first smaller K with the same design); K itself
    if it has no row or no twin."""
    k = K
    while True:
        r = next((r for r in k_curve if r["units"] == units and r["K"] == k), None)
        if r is None or r.get("same") is None:
            return k
        k = r["same"]


def arm_map(k_curve: list[dict]) -> dict[str, tuple[str, str | None]]:
    """Combination key → (run name, the twin's K if a twin): the run of the combination's
    smallest equivalent K (`equivalent_k`, `ARMS`); a combination without a run is not in the
    map."""
    out = {}
    for K in PACK_TYPES:
        for a in PACK_SIZES:
            k = equivalent_k(k_curve, K, a)
            if (k, a) in ARMS:
                out[key(K, a)] = (ARMS[(k, a)], None if k == K else str(k))
    return out


def missing(k_curve: list[dict]) -> list[str]:
    m = arm_map(k_curve)
    return [key(K, a) for K in PACK_TYPES for a in PACK_SIZES if key(K, a) not in m]


def results(game_record: dict, analysis: dict) -> dict:
    """`{"<K>|<pack size>": {"summary": {...}, "rows": [...]}}`, in the order of `PARAMETERS`."""
    runs = game_record.get("runs") or {}
    out = {}
    for name, (arm, twin_k) in arm_map(analysis["k_curve"]).items():
        e = runs.get(arm)
        if e is None or "metrics" not in e:
            raise RuntimeError(f"{name}: no measured {arm} run in game.json (run python -m size_and_pack.game grid first)")
        count = {}
        for d in (e.get("assignment") or {}).values():
            count[d] = count.get(d, 0) + 1
        # pattern names ("1-2-2-1-1") sort the same way in both editions
        rows = [{"pattern": d, "stores": n} for d, n in sorted(count.items(), key=lambda x: (-x[1], x[0]))]
        out[name] = {"summary": {card: round_value(e["metrics"][metric], dp)
                                 for card, (metric, dp) in SUMMARY_METRICS.items()},
                     "rows": [{**r, "run": arm, "same": None if twin_k is None else f"K = {twin_k}"}
                              for r in rows]}
    return out


def _version(body: dict) -> str:
    t = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(t.encode("utf-8")).hexdigest()[:12]


def twins(k_curve: list[dict]) -> dict[str, str]:
    """A combination without a run of its own → the combination with the same patterns and
    assignment (`equivalent_k`)."""
    return {key(K, a): key(equivalent_k(k_curve, K, a), a) for K in PACK_TYPES for a in PACK_SIZES
            if equivalent_k(k_curve, K, a) != K}


def build_content(game_record: dict | None = None, analysis: dict | None = None) -> dict:
    """The demo file's content: `{version, parameters, twins, results}`."""
    game_record = _read(GAME, "python -m size_and_pack.game grid") if game_record is None else game_record
    analysis = _read(ANALYSIS, "python analysis.py") if analysis is None else analysis
    body = {"parameters": PARAMETERS, "twins": twins(analysis["k_curve"]),
            "results": results(game_record, analysis)}
    return {"version": _version(body), **body}


def text(content: dict) -> str:
    """The JSON text; `ValueError` if it exceeds the budget (`BUDGET`, spec §8)."""
    t = json.dumps(content, ensure_ascii=False, indent=1)
    if len(t.encode("utf-8")) >= BUDGET:
        raise ValueError(f"the scenario file exceeds the budget: {len(t.encode('utf-8'))} bytes ≥ {BUDGET}")
    return t


def write(content: dict, path: Path = TARGET) -> Path:
    path = Path(path)
    path.write_text(text(content) + "\n", encoding="utf-8", newline="\n")
    return path


if __name__ == "__main__":
    print(f"written: {write(build_content())}")
