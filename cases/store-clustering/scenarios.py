"""The demo dial's scenarios (run by hand; not part of the build).

    cd cases\\store-clustering
    ..\\..\\.venv\\Scripts\\python scenarios.py   # site/src/data/scenarios/store-grouping.json

The dial has two axes (spec §8): the feature set {S1 sales mix, S2 mix + size + season, S4
assortment-adjusted S2} × the number of clusters k {4, 5, 6, 7, 8} = 15 combinations; the method k-means
(the recommendation's method). On the dial k is the user's: the k rule without the referee does not
apply here, the demo shows "what happens when k changes".

**From `output/result.json` only.** The values are read from the `demo` block of
`python -m store_clustering.game`; this file does not run the clustering or read the data. Without
`result.json`: `RuntimeError`.

The result cards (`SUMMARY_METRICS`, in this order; the measure names are the site's,
`site/src/components/Demo.astro`, `LABELS`): agreement with the referee (ARI against the hidden
segment), stability (clustering again 50 times with 80% of the stores, the mean ARI with the full
partition; `learn.stability`), the smallest cluster's store count, silhouette. The ratios to three
decimals (the report's DEMO section prints with the same rounding). `rows`: the clusters from largest
to smallest, the store count and the cluster's most distinctive feature (`learn.profile`).

`version` is a digest of the content (no date or commit): two productions from the same `result.json`
are byte for byte the same.
"""

import hashlib
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
RESULT = OUTPUT / "result.json"
SERIES = "store-grouping"
TARGET = ROOT.parents[1] / "site" / "src" / "data" / "scenarios" / f"{SERIES}.json"
BUDGET = 500 * 1024

FAMILIES = ("S1", "S2", "S4")
KS = (4, 5, 6, 7, 8)

PARAMETERS = [
    {"name": "family", "label": "Feature set", "values": list(FAMILIES),
     "value_labels": {"S1": "sales mix", "S2": "mix + size + season",
                      "S4": "assortment-adjusted mix + size + season"}},
    {"name": "k", "label": "Number of clusters", "values": list(KS),
     "value_labels": {str(k): f"{k} clusters" for k in KS}},
]

# demo measure → (the `result.json` demo field, decimals)
SUMMARY_METRICS = {"referee_ari": ("ari", 3), "stability": ("stability", 3), "smallest_cluster": ("smallest", 0),
                   "silhouette": ("silhouette", 3)}

_ATTRIBUTE = {"subcategory": "subcategory", "price_segment": "price segment", "fit": "fit"}
_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December")
_SCALE = {"log_daily_revenue": "daily revenue", "log_area_sqm": "m²", "log_capacity": "capacity"}   # features._scale columns


def feature_name(column: str) -> str:
    """A feature column's readable name: `mix/Collection/fit/regular` → "Collection · fit · regular"."""
    p = str(column).split("/")
    block = p[0]
    in_stock = " (per in-stock day)" if block.endswith("_in_stock") else ""
    if block.startswith("mix") and len(p) == 4:
        return f"{p[1]} · {_ATTRIBUTE.get(p[2], p[2])} · {p[3]}{in_stock}"
    if block.startswith("size") and len(p) == 2:
        return f"size order {p[1]}{in_stock}"
    if block.startswith("season") and len(p) == 2 and p[1].isdigit() and 1 <= int(p[1]) <= 12:
        return f"{_MONTHS[int(p[1]) - 1]} share{in_stock}"
    if block == "scale" and len(p) == 2:
        return _SCALE.get(p[1], p[1])
    return str(column)


def key(family: str, k: int) -> str:
    return f"{family}|{k}"


def round_to(value: float, decimals: int):
    """Half up, from the short decimal form (`repr`): the rule of `report.shown` / `report.s`, the demo and the
    report print the same value (0.2805 → 0.281; binary `round` would give 0.28)."""
    d = Decimal(repr(float(value))).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    return float(d) if decimals else int(d)


def read(path: Path = RESULT) -> dict:
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(f"{path} does not exist: first `python -m store_clustering.game`")
    return json.loads(path.read_text(encoding="utf-8"))


def results(result: dict) -> dict:
    """`{"<family>|<k>": {"summary": {...}, "rows": [...]}}`, in `PARAMETERS` order."""
    demo = result.get("demo") or {}
    out = {}
    for a in FAMILIES:
        for k in KS:
            d = demo.get(key(a, k))
            if d is None:
                raise RuntimeError(f"{key(a, k)}: not in the demo block of result.json (first python -m "
                                   "store_clustering.game)")
            out[key(a, k)] = {
                "summary": {card: round_to(d[field], b) for card, (field, b) in SUMMARY_METRICS.items()},
                "rows": [{"cluster": i + 1, "stores": int(c["stores"]), "distinctive": feature_name(c["feature"])}
                         for i, c in enumerate(d["clusters"])]}
    return out


def _version(body: dict) -> str:
    m = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(m.encode("utf-8")).hexdigest()[:12]


def build(result: dict | None = None) -> dict:
    """The demo file's content: `{version, parameters, results}`."""
    if result is None:
        result = read()
    body = {"parameters": PARAMETERS, "results": results(result)}
    return {"version": _version(body), **body}


def text(content: dict) -> str:
    """The JSON text; `ValueError` if it exceeds the budget (`BUDGET`; spec §8)."""
    m = json.dumps(content, ensure_ascii=False, indent=1)
    if len(m.encode("utf-8")) >= BUDGET:
        raise ValueError(f"the scenario file exceeds the budget: {len(m.encode('utf-8'))} bytes ≥ {BUDGET}")
    return m


def write(content: dict, path: Path = TARGET) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text(content) + "\n", encoding="utf-8", newline="\n")
    return path


if __name__ == "__main__":
    print(f"written: {write(build())}")
