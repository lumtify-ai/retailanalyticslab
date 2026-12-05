"""EVERY published number of the Size and pack series (6 articles, `/assortment/size-and-pack/`) is printed here (v4).

    cd cases\\size-and-pack
    set PYTHONIOENCODING=utf-8
    ..\\..\\.venv\\Scripts\\python -m size_and_pack.game grid      # output/game.json (runs, measurement)
    ..\\..\\.venv\\Scripts\\python analysis.py                     # output/analysis.json (without runs)
    ..\\..\\.venv\\Scripts\\python -m size_and_pack.story_run      # output/story.json
    ..\\..\\.venv\\Scripts\\python scenarios.py                    # the demo JSON
    ..\\..\\.venv\\Scripts\\python report.py > output\\report.txt
    ..\\..\\.venv\\Scripts\\python report.py --draft              # a format check with missing inputs
    ..\\..\\.venv\\Scripts\\python report.py --small              # output/small/ (development)

Standing rule: a number is added here before it enters an article; the shared number check
(`python -m retail_analytics.number_check --articles ../../site/src/content/article/assortment/size-and-pack
--report output/report.txt`) checks that every number in the articles appears in this output. Numbers are
printed in English (thousands comma, decimal point, `12.3%`, `−0.32`, money as `TRY 12,503`). Invented
numbers are forbidden; hand-set narrative values are only in NARRATIVE ASSUMPTIONS. The report prints
calendar dates (traceability); the articles print no dates or years.

Sections (`SECTIONS`, in this order; spec §5). Each headline question is a single `QUESTION n · …` line in
its section (the answer from the printed values; the direction words and "the same" from the computed
value):

    DATA                  scope, game options, ns
    PACK                  Lumoda's pack, the chain curve, the buy / DC / initial allocation / replenishment
                          size shares, the ways to split the pack (QUESTION 1)
    CURVE                 raw / corrected / shrunk, profile, chain; with and without the referee; censoring;
                          κ; the unreadable store; the split by line (QUESTION 2)
    DESIGN                patterns per arm, assignment, profile × pattern, mismatch; the two DC definitions (R16)
    ARMS                  path 0: headline (first weeks) and season metrics; differences from Lumoda
    PATHS                 5 demand paths: values, min / median / max, ahead on k/5, one decimal
    K CURVE               mismatch without runs and the metrics of the K values run; store-specific, the
                          oracle (QUESTION 4, 5)
    ABLATION              the 12-unit pack, the curve without the censoring correction (QUESTION 6)
    CLUSTERING CROSSTAB   size profile × sales-mix cluster (QUESTION 3)
    STORY                 the scene, the relaxed conditions, the referee, the alternative
    DEMO                  combinations, missing combinations, the site file
    NARRATIVE ASSUMPTIONS
    CONSERVATION          validation = Initial allocation's Lumoda; clipping 0; same goods (7-unit); in the
                          12- and 14-unit arms the shipped-unit difference = the conversion difference, the
                          option limit; Initial allocation keys; inputs

The report is first written to a buffer; if a conservation check fails or an input is missing or stale (a
grid run missing, not measured with today's measure code or without its cache folder; `analysis.json` or
`story.json` not written with today's code; the demo file not the same as `scenarios.build_content()`) not a
single line goes to stdout, the message goes to stderr, exit code 1 (`Missing`). `--draft` passes over the
sections that rest on a missing input with "[missing: …]" and lists them at the end (exit code 2; this output
cannot be a source for the articles); `--small` reads the SMALL scale's outputs (always a draft). Every
difference and ratio printed is computed from the printed operands (`shown`, `diff`, `ratio`); a one-decimal
difference is the two-decimal difference rounded once (`diff1`): one value for one quantity. Measured time is
not printed. This file reads no data and runs no simulation.

The English report has the Turkish report's lines in the same order and the same numbers and ids in each
line in the same order (the parity tests compare them). The labels it sorts (profiles, line groups, store
ids) sort in the Turkish edition's order (`size_and_pack.ordering`).

Reading notes: the measures with the referee (L1 to the true share, ARI, the oracle) enter no choice, they
measure afterwards. The headline metrics are the first weeks (spec §0/12: Lumoda's replenishment knows the
store's sizes, the gap is in the first weeks; Ruling R19): first-4-weeks availability, size loss share and
broken sets (`*_first4`); their season-long counterparts are printed beside them; the first size to sell
out is the first one to run out after the initial allocation arrives. `gross_profit_try` is net sales −
cost of goods.
"""

import argparse
import contextlib
import io
import json
import math
import statistics
import sys
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import analysis
import scenarios
from size_and_pack import constants, game, ordering, story_run

ROOT = Path(__file__).resolve().parent

NARRATIVE_ASSUMPTIONS = {
    "cast": "the Istanbul stores are Ali's, the Anatolian (outside Istanbul) stores Veli's (allocators); Pelin "
            "the planner; Pars the analyst who opens the data (the series' cast)",
    "dc": "the design's per-size DC constraint is built from the first order's units known at the decision; the "
          "units quality control rejects (at delivery, mostly after the decision day) are taken off only in the "
          "pre-check and in conservation (Ruling R16); whether the designs agree under both definitions is in DESIGN",
    "first_weeks": "the \"first weeks\" of the headline metrics are Initial allocation's first 4 weeks (28 days "
                   "from the arrival of the initial allocation)",
    "story_window": "in the story \"sells out in the first weeks\": a day off the shelf in the first full weeks after "
                    "arrival (strictly 2 weeks); \"stays on the shelf\": no day off the shelf in the 8-week window "
                    "and goods left at its end",
    "first_condition": "in the story the condition \"the target sizes sell out before the other sizes\" was not in "
                       "the first design; it was added after a weak scene was seen in the real data (a selection "
                       "condition set after the results were seen; the scene chosen without it is in STORY)",
    "independence": "two partitions count as \"independent\": the absolute ARI is below 0.05 (a narrative "
                    "threshold; the ARI is printed)",
    "near_tie": "\"by a hair\": the two mean L1 values differ by less than 1% of the smaller (a narrative "
                "threshold; both values are printed)",
}
INDEPENDENT_ARI = 0.05
NEAR_TIE = 0.01

# metric → (kind, decimals): y percentage (the value is already a percentage), s number, t TRY
FORMAT = {"availability_first4": ("y", 2), "size_loss_share_first4": ("y", 2), "broken_pair_share_pct_first4": ("y", 2),
          "size_loss_share": ("y", 2), "broken_pair_share_pct": ("y", 2),
          "availability": ("y", 2), "season_end_leftover_pct": ("y", 2), "full_price_str": ("y", 2),
          "lost_sales_rate": ("y", 2), "gross_profit_try": ("t", 0), "markdown_try": ("t", 0),
          "initial_allocation_units": ("s", 0), "replenishment_units": ("s", 0), "sold_out_cell_pct": ("y", 1),
          "clipped_units": ("s", 0),
          **{f"{a}_{b}": ("y", 1) for a in ("first_sold_out_size", "left_in_dc_size") for b in range(1, 6)}}
HEADLINE = (("availability_first4", "first 4 wk avail."), ("size_loss_share_first4", "first 4 wk size loss"),
            ("broken_pair_share_pct_first4", "first 4 wk broken sets"))
SEASON = (("availability", "season avail."), ("size_loss_share", "season size loss"),
          ("broken_pair_share_pct", "season broken sets"), ("season_end_leftover_pct", "end-of-season left"),
          ("full_price_str", "full-price STR"), ("gross_profit_try", "gross profit TRY"))
METRICS = HEADLINE + SEASON
HIGHER_IS_BETTER = {"availability_first4": True, "size_loss_share": False, "broken_pair_share_pct": False,
                    "size_loss_share_first4": False, "broken_pair_share_pct_first4": False,
                    "availability": True, "season_end_leftover_pct": False, "full_price_str": True,
                    "gross_profit_try": True, "lost_sales_rate": False}
ARM_NAMES = {"validation": "L0 Lumoda 1-2-2-1-1", "p1": "P1 single 7-unit", "p2": "P2 two 7-unit",
             "p1_12": "P1 single 12-unit", "p3_12": "P3 three 12-unit", "p2_12": "P2 two 12-unit",
             "p1_14": "P1 14-unit 2-2-4-4-2", "pm_12": "PM store-specific 12-unit",
             "p2_raw": "P2 raw curve (ablation)"}
PATH_COMPARISONS = (("p1", "validation"), ("p2", "validation"), ("p3_12", "validation"), ("p2", "p1"),
                    ("p3_12", "p2"))


class Missing(Exception):
    """An input the report rests on is missing or stale (stderr, exit 1; in a draft the section is skipped)."""

    def __init__(self, *what: str):
        super().__init__("; ".join(what))
        self.what = list(what)


# ---------------------------------------------------------------------------
# Format
# ---------------------------------------------------------------------------

def _none(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _is_zero(text: str) -> bool:
    return text.lstrip("-").replace(".", "").replace(",", "").strip("0") == ""


def s(x, decimals: int = 0) -> str:
    """An English number: 1,234,567 · 0.55 · −3.2 (a negative that rounds to zero has no sign)."""
    if _none(x):
        return "—"
    if isinstance(x, int) and not isinstance(x, bool) and decimals == 0:
        text = f"{x:,}"
    else:
        text = f"{shown(x, decimals):,.{decimals}f}"
    if _is_zero(text):
        text = text.lstrip("-")
    return text.replace("-", "−")


def y(x, decimals: int = 1) -> str:
    """A percentage, x a ratio: 0.123 → 12.3%; negative → −3.2%."""
    return "—" if _none(x) else pct(100 * float(x), decimals)


def pct(x, decimals: int = 1) -> str:
    """A percentage, x already a percentage: 65.102 → 65.1%."""
    if _none(x):
        return "—"
    body = s(abs(float(x)), decimals)
    return ("−" if x < 0 and not _is_zero(body) else "") + body + "%"


def signed(x, decimals: int = 0) -> str:
    """A signed number: +1.23 · −0.32 · 0.00."""
    text = s(x, decimals)
    return text if text.startswith("−") or text == "—" or _is_zero(text) else "+" + text


def try_(x) -> str:
    """Whole TRY and million TRY: TRY 116,405,702 (TRY 116.4 million)."""
    return "—" if _none(x) else f"TRY {s(x)} (TRY {s(float(x) / 1e6, 1)} million)"


def shown(x, decimals: int = 0) -> float:
    """The value `s(x, decimals)` prints (half up, in decimal arithmetic)."""
    q = Decimal(1).scaleb(-decimals)
    return float(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))


def diff(a, b, decimals: int = 0) -> float:
    """b − a, both as printed with `decimals` places."""
    return shown(shown(b, decimals) - shown(a, decimals), decimals)


def one_decimal(x2) -> float:
    """A two-decimal value rounded once, half away from zero (in decimal arithmetic)."""
    return float(Decimal(f"{float(x2):.2f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def diff1(a, b) -> float:
    """b − a, one decimal: the two-decimal difference (`diff(a, b, 2)`) rounded once. The two-decimal and the
    one-decimal form of one quantity are one value in the report; it is not the difference of one-decimal
    levels."""
    return one_decimal(diff(a, b, 2))


def ratio(a, b, decimals_a: int = 0, decimals_b: int = 0) -> float | None:
    """a / b, both as printed."""
    den = shown(b, decimals_b)
    return shown(a, decimals_a) / den if den else None


def share_text(n: int, d: int) -> str:
    return f"{n}/{d} ({y(n / d)})" if d else f"{n}/{d}"


def heading(text: str) -> None:
    print(f"\n=== {text} ===")


def sub(text: str) -> None:
    print(f"\n--- {text} ---")


def question(n: int, text: str) -> None:
    print(f"QUESTION {n} · {text}")


def fmt(name: str, x) -> str:
    """The metric in its own format (`FORMAT`)."""
    kind, n = FORMAT.get(name, ("s", 2))
    return pct(x, n) if kind == "y" else f"TRY {s(x, n)}" if kind == "t" else s(x, n)


def fmt_diff(name: str, a, c) -> str:
    """c − a in the metric's format (a percentage in points, two decimals and once rounded to one decimal)."""
    kind, n = FORMAT.get(name, ("s", 2))
    if kind == "y":
        return f"{signed(diff(a, c, n), n)} pts ({signed(diff1(a, c), 1)})" if n == 2 else \
            f"{signed(diff(a, c, n), n)} pts"
    return ("TRY " if kind == "t" else "") + signed(diff(a, c, n), n)


def patterns_text(d: list[str]) -> str:
    return " + ".join(d)


def shares_text(p, decimals: int = 1) -> str:
    return " / ".join(y(x, decimals) for x in p)


def buffered(body) -> tuple[int, str]:
    """Runs `body()` with stdout buffered: (0, text) or, if the conservation checks fail, (1, "") and the
    message on stderr."""
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            body()
    except AssertionError as e:
        print(e, file=sys.stderr)
        return 1, ""
    except Missing as e:
        print("Missing: " + "\n  ".join(e.what), file=sys.stderr)
        return 1, ""
    return 0, buffer.getvalue()


def conservation(checks: list[tuple[str, bool]]) -> int:
    """Every check must hold; those that fail raise an AssertionError with their names. Returns: the number
    of checks."""
    if not checks:
        raise AssertionError("conservation: no checks at all")
    failed = [name for name, ok in checks if not bool(ok)]
    if failed:
        raise AssertionError("conservation broken:\n  " + "\n  ".join(failed))
    return len(checks)


def _table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    print("  " + "  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    for r in rows:
        print("  " + "  ".join(c.ljust(w) for c, w in zip(r, widths)))


def _crosstab(c: dict, name: str) -> None:
    _table([name] + [str(x) for x in c["columns"]] + ["total"],
           [[str(row)] + [str(x) for x in r] + [str(sum(r))] for row, r in zip(c["rows"], c["values"])])


def ari(a: list, c: list) -> float:
    """The adjusted Rand index (two label sequences; the same formula as scikit-learn's, no dependency)."""
    n = len(a)
    table: dict = {}
    for x, z in zip(a, c):
        table[(x, z)] = table.get((x, z), 0) + 1
    sa: dict = {}
    sc: dict = {}
    for (x, z), k in table.items():
        sa[x] = sa.get(x, 0) + k
        sc[z] = sc.get(z, 0) + k
    total = sum(math.comb(k, 2) for k in table.values())
    ta, tc = sum(math.comb(k, 2) for k in sa.values()), sum(math.comb(k, 2) for k in sc.values())
    expected = ta * tc / math.comb(n, 2) if n > 1 else 0.0
    most = (ta + tc) / 2
    return 1.0 if most == expected else (total - expected) / (most - expected)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


@dataclass
class Data:
    game: dict
    analysis: dict | None
    story: dict | None
    clusters: dict | None
    demo_file: dict | None
    scale: str = "full"
    draft: bool = False
    demo_bytes: int | None = None
    valid: set = field(default_factory=set)
    missing: list = field(default_factory=list)


def _json(path: Path) -> dict | None:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def run_folder(cache: Path, e: dict) -> Path:
    """The record's simulation folder (`simulation.run`: `<name>_<key[:20]>`); for an alias, its base's."""
    return Path(cache) / f"{e.get('same') or e['name']}_{e['key'][:20]}"


def valid_runs(game_record: dict, measure_code: str, cache: Path) -> tuple[set, list]:
    """The grid's (`game.grid_list("all")`) records that are measured and in the cache; and what is missing."""
    runs = game_record.get("runs", {})
    ok, missing = set(), []
    for path, arm in game.grid_list("all"):
        name = game.run_name(path, arm)
        e = runs.get(name)
        if e is None or "metrics" not in e:
            missing.append(f"game.json: {name} missing (python -m size_and_pack.game grid)")
        elif e.get("measure_code") != measure_code:
            missing.append(f"game.json: {name} not measured with today's measure code (grid again: it measures "
                           "from the cache)")
        else:
            m = run_folder(cache, e) / "meta.json"
            if not m.is_file() or json.loads(m.read_text(encoding="utf-8")).get("key") != e["key"]:
                missing.append(f"cache: {name} run {m.parent.name} missing or its key differs")
            else:
                ok.add(name)
    return ok, missing


def _clusters():
    try:
        from store_clustering import game as clustering_game
        return clustering_game.read_clusters(measure=False), None
    except (FileNotFoundError, ValueError) as e:
        return None, f"clusters.json could not be read: {e}"


def prepare(*, small: bool = False, draft: bool = False, output: Path | None = None, demo_path: Path | None = None,
            measure_code: str | None = None, analysis_code: str | None = None, story_code: str | None = None,
            cache: Path | None = None, clusters=None) -> Data:
    """Reads the inputs and checks they are fresh. In the strict mode a missing or stale input is `Missing`;
    in a draft it is written to `Data.missing`. `game.json` is needed in both modes."""
    scale = "small" if small else "full"
    output = Path(output) if output is not None else (constants.OUTPUT / "small" if small else constants.OUTPUT)
    demo_path = scenarios.TARGET if demo_path is None else Path(demo_path)
    cache = constants.OUTPUT / "runs" if cache is None else Path(cache)
    o = _json(output / "game.json")
    if o is None:
        raise Missing(f"{output / 'game.json'} missing: first python -m size_and_pack.game grid")
    problems = []
    if o.get("scale") != scale:
        problems.append(f"game.json at scale {o.get('scale')} (expected {scale})")
    valid, missing = valid_runs(o, game.measure_code() if measure_code is None else measure_code, cache)
    problems += missing
    a = _json(output / "analysis.json")
    if a is None:
        problems.append("analysis.json missing (python analysis.py)")
    else:
        if a.get("code") != (analysis.code_digest() if analysis_code is None else analysis_code):
            problems.append("analysis.json not written with today's code (python analysis.py)")
        if a.get("scale") != scale:
            problems.append(f"analysis.json at scale {a.get('scale')}")
    h = None if small else _json(output / "story.json")
    if small:
        problems.append("story.json only at FULL scale (the published data)")
    elif h is None:
        problems.append("story.json missing (python -m size_and_pack.story_run)")
    elif h.get("code") != (story_run.code_digest() if story_code is None else story_code):
        problems.append("story.json not written with today's code (python -m size_and_pack.story_run)")
    if clusters is None:
        clusters, error = _clusters()
        if error:
            problems.append(error)
    demo = _json(demo_path)
    if demo is None:
        problems.append(f"{demo_path.name} missing (python scenarios.py)")
    if small:
        problems.append("SMALL scale: a development output")
    if problems and not (draft or small):
        raise Missing(*problems)
    return Data(game=o, analysis=a, story=h, clusters=clusters, demo_file=demo, scale=scale, draft=draft or small,
                demo_bytes=demo_path.stat().st_size if demo is not None else None, valid=valid, missing=problems)


# ---------------------------------------------------------------------------
# Shortcuts
# ---------------------------------------------------------------------------


def R(v, name: str) -> dict:
    """The record of a measured run that is valid in the cache; otherwise `Missing`."""
    if name not in v.valid:
        raise Missing(f"run {name}")
    return v.game["runs"][name]


def M(v, name: str) -> dict:
    return R(v, name)["metrics"]


def A(v) -> dict:
    if v.analysis is None:
        raise Missing("analysis.json")
    return v.analysis


def arm_name(arm: str) -> str:
    return ARM_NAMES.get(arm, arm)


def paths(v) -> list[int]:
    return [0, *game.PATHS]


def name_(path: int, arm: str) -> str:
    return game.run_name(path, arm)


def most_frequent_first_sold_out(o: dict) -> int:
    return max(range(1, 6), key=lambda i: (shown(o[f"first_sold_out_size_{i}"], 1), -i))


def k_row(v, units: int, K_) -> dict | None:
    return next((r for r in A(v)["k_curve"] if r["units"] == units and r["K"] == K_), None)


def k_run(v, units: int, K_) -> tuple[str | None, object]:
    """(Run name, the run's K): the run of the smallest K giving the same patterns and assignment as the
    (units, K) design (`scenarios.equivalent_k`); (None, None) if it was not run."""
    k = scenarios.equivalent_k(A(v)["k_curve"], K_, units)
    arm = scenarios.ARMS.get((k, units))
    return (arm, k) if arm is not None else (None, None)


def _compare_table(v, arms: list[str], metrics=METRICS) -> None:
    _table(["arm"] + [h for _, h in metrics],
           [[arm_name(k)] + [fmt(m, M(v, k)[m]) for m, _ in metrics] for k in arms])


def _diff_line(v, a: str, c: str, metrics=METRICS) -> str:
    oa, oc = M(v, a), M(v, c)
    return " · ".join(f"{h} {fmt_diff(m, oa[m], oc[m])}" for m, h in metrics)


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def data_section(v, ek) -> None:
    d = A(v)["data"]
    scope = d["scope"]
    ist = sum(r["istanbul"] for r in scope)
    new = [r for r in scope if r["new"]]
    print(f"  decision day {d['decision_day']} (SS25's first Collection decision day; the same as Initial allocation "
          "and Store clustering)")
    print(f"  scope: {s(len(scope))} physical, non-outlet stores (Store clustering's scope): Istanbul {s(ist)} "
          f"(Ali's), Anatolia {s(len(scope) - ist)} (Veli's)")
    for r in new:
        print(f"  new store (clustering threshold): {r['store_id']} {r['name']} ({r['city']}, {r['type']}), "
              f"{r['history_weeks']} weeks with sales")
    print(f"  game: SS25 Collection initial allocation, {s(d['game_options'])} options = five-size "
          f"{s(d['five_size_options'])} + one-size (accessories, they stay in the standard pack) "
          f"{s(d['game_options'] - d['five_size_options'])}")
    print("  size sets (game options): " + " · ".join(f"{a} {s(n)}" for a, n in d["size_sets"].items()))
    ns = d["ns"]
    print(f"  ns (Lumoda's packs shipped after the engine, store × option; spec §0/11): {s(ns['cells'])} cells, "
          f"{s(ns['packs'])} packs, {s(ns['stores'])} stores")
    ek += [("DATA: game options = five-size + accessories", sum(d["size_sets"].values()) == d["game_options"]),
           ("DATA: the stores receiving packs are in the scope", ns["stores"] <= len(scope)),
           ("DATA: the ids are unique", len({r["store_id"] for r in scope}) == len(scope))]


def pack_section(v, ek) -> None:
    p = A(v)["pack"]
    L = p["lumoda"]
    a = p["units"]
    pt = p["pack_table"]
    single = pt["pack_types_per_set"] == [1] and pt["patterns"] == ["-".join(map(str, L))]
    print(f"  published pack table: {s(pt['five_size_sets'])} five-size sets, pack types per set "
          f"{'/'.join(s(x) for x in pt['pack_types_per_set'])}, content {', '.join(pt['patterns'])}; one-size "
          f"{s(pt['one_size_sets'])} sets ({'/'.join(s(x) for x in pt['one_size_units'])} units)")
    print(f"  Lumoda's pack{', the only one in every five-size set' if single else ''}: {'-'.join(map(str, L))} "
          f"({s(a)} units; size shares {shares_text([x / a for x in L])})")
    print(f"  chain sales curve (before the decision, physical stores): {shares_text(p['chain'])}")
    ways_all, ways_core = math.comb(a + 4, 4), math.comb(a - 3 + 4, 4)
    print(f"  ways to split a {s(a)}-unit pack over five sizes: {s(ways_all)}; with at least one of each core size "
          f"(2–4): {s(ways_core)} (the design's candidates {s(p['candidates_7'])}); in a 12-unit pack "
          f"{s(math.comb(16, 4))} and {s(math.comb(13, 4))} (candidates {s(p['candidates_12'])})")
    a7, a12 = constants.PACK_UNITS, game.ARMS["p3_12"].units
    print(f"  the smallest share a size can take in a pack (1 unit): in a {s(a7)}-unit pack 1/{s(a7)} = {y(1 / a7)}, "
          f"in a {s(a12)}-unit pack 1/{s(a12)} = {y(1 / a12)}")
    sub("units and shares by size of the five-size game options (size 1 → 5)")
    rows = []
    for label, k in (("first order (buy)", "initial_order"), ("DC (net of defects)", "dc"),
                     ("Lumoda initial allocation", "initial_allocation_sizes"),
                     ("Lumoda replenishment", "replenishment")):
        x = p[k]
        rows.append([label, " / ".join(s(int(n)) for n in x), shares_text([n / sum(x) for n in x])])
    _table(["", "units", "share"], rows)
    first = p["initial_allocation_sizes"]
    in_ratio = all(first[i] * L[0] == L[i] * first[0] for i in range(5))
    if in_ratio:
        print("  the initial allocation is exactly in pack ratio (every size = the pack's content × the number of packs)")
    left1 = diff(first[0], p["dc"][0], 0)
    print(f"  size 1: DC {s(p['dc'][0])}, initial allocation {s(first[0])} (left in the DC {s(left1)})"
          + ("; size 1 runs out in the initial allocation (the pack asks for as many of size 1 as the DC holds)"
             if left1 == 0 else ""))
    k1 = k_row(v, a, 1)
    lu = k_row(v, a, "lumoda")
    st = p["store_l1"]
    other = k1 is not None and k1["patterns"] != ["-".join(map(str, L))]
    print(f"  L1 distance of Lumoda's pack (size shares, 0–2): from the chain {s(p['chain_l1'], 3)}; from the store "
          f"curves (without the referee, {s(st['stores'])} readable stores) mean {s(st['mean'], 3)}, min {s(st['min'], 3)}, "
          f"max {s(st['max'], 3)} ({st['max_store']}); from the true demand share (with the referee, "
          f"{s(p['true_l1']['stores'])} stores) mean {s(p['true_l1']['mean'], 3)}")
    if lu and k1:
        print(f"  expected shortfall in units (per pack, against the store curve, weighted by Lumoda's shipped packs): "
              f"Lumoda {s(lu['per_pack'], 4)} · best single {s(a)}-unit pack {patterns_text(k1['patterns'])} "
              f"{s(k1['per_pack'], 4)}" + ("; the best single pack is not Lumoda's" if other else ""))
    question(1, f"How far is Lumoda's pack from the size curve of the chain and of the stores? The pack's size shares "
                f"{shares_text([x / a for x in L])}, the chain {shares_text(p['chain'])}: L1 to the chain "
                f"{s(p['chain_l1'], 3)}, to the store curves mean {s(st['mean'], 3)} (max {s(st['max'], 3)}); expected "
                "shortfall per pack "
                + (f"{s(lu['per_pack'], 4)} (best single pack {s(k1['per_pack'], 4)})" if lu and k1 else "—"))
    ek += [("PACK: candidates = ways to split with the core sizes", p["candidates_7"] == ways_core
            and p["candidates_12"] == math.comb(13, 4)),
           ("PACK: initial allocation ≤ DC (size by size)", all(x <= d for x, d in zip(first, p["dc"]))),
           ("PACK: DC ≤ first order", all(d <= o for d, o in zip(p["dc"], p["initial_order"]))),
           ("PACK: Lumoda's initial allocation in pack ratio", in_ratio)]


def curve_section(v, ek) -> None:
    e = A(v)["curve"]
    l1 = e["l1"]
    print(f"  {s(e['stores'])} stores; readable curve (five-size sales in the window ≥ {s(e['min_units'])} units, R7) "
          f"{s(e['readable'])}, unreadable {', '.join(e['unreadable']) or 'none'}")
    print(f"  sample (units): readable median {s(e['n_median'])}, min {s(e['n_min'])}; shrinkage weight w = "
          f"n / (n + κ): median {s(e['weight_median'], 3)}, min {s(e['weight_min'], 3)}")
    sub(f"mean L1 to the true demand share (with the referee; {s(e['l1_stores'])} readable stores; 0–2)")
    _table(["curve", "L1"], [[a, s(l1[k], 4)] for a, k in (("raw sales share", "raw"),
                                                         ("censoring-corrected", "corrected"),
                                                         ("shrunk (final curve)", "shrunk"),
                                                         ("profile curve", "profile"), ("chain", "chain"))])
    cens = diff(l1["raw"], l1["corrected"], 4)
    shr = diff(l1["corrected"], l1["shrunk"], 4)
    print(f"  the censoring correction changes L1 by {signed(cens, 4)}; shrinkage by {signed(shr, 4)}"
          + (f" (in this data shrinkage does not change the result, Ruling R6; median w {s(e['weight_median'], 3)})"
             if abs(shr) < 0.001 else ""))
    print(f"  size of the censoring (|corrected − raw| size share, readable store × size): mean "
          f"{s(100 * e['censoring_mean'], 2)} pts, max {s(100 * e['censoring_max'], 2)} pts; raw ↔ corrected curve L1 "
          f"mean {s(e['raw_corrected_l1']['mean'], 4)}, max {s(e['raw_corrected_l1']['max'], 4)}")
    t = e["censoring_diagnosis"]
    print(f"  the correction's cost (diagnosis): cells with no stock but with sales {s(t['stockless_sold_cells'])} "
          f"({s(t['stockless_sold_units'])} units out of {s(t['units'])}), cells with 1–2 in-stock days "
          f"{s(t['few_day_cells'])}, sparse cells {s(t['sparse_cells'])} (share of the corrected demand "
          f"{y(t['sparse_demand_share'], 2)})")
    grid = e["kappa_grid"]
    tab = e.get("kappa_table") or []
    at_edge = e["kappa"] == max(grid)
    print(f"  κ (without the referee; the L1 of the curve built at the SS24 decision from the realised share of SS24 "
          f"Collection's first 8 weeks): chosen {s(e['kappa'])}"
          + (" (the top of the grid; the grid was not widened after the results were seen, Ruling R8)" if at_edge else ""))
    if tab:
        print("    " + " · ".join(f"κ {s(r['kappa'])} {s(r['l1'], 6)}" for r in tab))
        lo, hi = min(r["l1"] for r in tab), max(r["l1"] for r in tab)
        print(f"    table range {s(lo, 6)} … {s(hi, 6)} (gap {s(diff(lo, hi, 6), 6)})")
    sub("split by line (Ruling R5): the curve is read from the pool (Collection + Basic/NOS); diagnostic rows")
    line = e["line"]
    _table(["line", "raw → truth", "corrected → truth (with referee)", "corrected → SS24 realised (without referee)",
            "censoring mean", "censoring max"],
           [[h, s(r["refereed_raw"], 4), s(r["refereed_corrected"], 4), s(r["unrefereed_corrected"], 4),
             s(100 * r["censoring_mean"], 2) + " pts", s(100 * r["censoring_max"], 2) + " pts"] for h, r in line.items()])
    # a tie breaks by the line group's Turkish name (ordering kind `line_group`)
    best_unref = min(line, key=lambda h: (shown(line[h]["unrefereed_corrected"], 4), ordering.key("line_group", h)))
    best_ref = min(line, key=lambda h: (shown(line[h]["refereed_corrected"], 4), ordering.key("line_group", h)))
    print(f"  the measure without the referee chooses the {best_unref} line, the measure with the referee the "
          f"{best_ref} line" + ("; the choice is made without the referee (Store clustering's R9 principle)"
                                if best_unref != best_ref else ""))
    st = e["stability"]
    print(f"  stability (without the referee): calibration decision day {st['calibration_day']} ↔ game decision day "
          f"corrected curve, over {s(st['stores'])} common readable stores mean L1 {s(st['l1'], 4)}")
    sub("profiles (k-means, k = 3; named by mean size order)")
    print("  profile (all stores): " + " · ".join(f"{p} {s(n)}" for p, n in e["profile"].items())
          + "; readable: " + " · ".join(f"{p} {s(n)}" for p, n in e["profile_readable"].items()))
    for p, r in e["profile_curve"].items():
        print(f"    {p}: {shares_text(r)}")
    print(f"  the profile's ARI against the hidden shift (referee: the effective shift, clipped to [−1, +1], Ruling R4; "
          f"{s(e['ari_stores'])} readable stores): {s(e['ari'], 3)}; stores at +2 in the raw draw "
          f"{s(e.get('raw_shift_2', 0))} (the same as +1 in demand)")
    _crosstab(e["profile_shift"], "profile \\ shift")
    sub("unreadable and small-sample stores")
    nc = e["new_choice"]
    lp, lz = nc.get("l1_profile"), nc.get("l1_chain")
    if lp is not None and lz is not None:
        hair = abs(lp - lz) < NEAR_TIE * min(lp, lz)
        print(f"  fallback curve rule (leave-one-out, without the referee, {s(nc['stores'])} stores): static profile L1 "
              f"{s(lp, 5)}, chain {s(lz, 5)} → {nc['choice']}" + (" (by a hair, Ruling R9)" if hair else "")
              + f"; static assignment hit rate {y(nc['hit_rate'])}")
    for m, r in e["new"].items():
        other_name, other = ("chain", r["l1_chain"]) if r["source"] == "profile" else ("static profile",
                                                                                       r["l1_static_profile"])
        verdict = "—" if other is None else ("poor" if r["l1_final"] > other else "good" if r["l1_final"] < other
                                             else "even")
        print(f"  {m}: n {s(r['n'])}, source {r['source']} (static profile {r['static_profile']}); hidden shift "
              f"{signed(r['shift'])}; L1 to the truth {s(r['l1_final'], 4)}, the unchosen {other_name} would give "
              f"{s(other, 4)} (by the referee the choice is {verdict})")
    for m, r in e["small_sample"].items():
        print(f"  {m}: n {s(r['n'])}, w {s(r['w'], 3)}, L1 to the truth {s(r['l1'], 4)}")
    question(2, f"How close is the size curve read from sales to the truth; what do the censoring correction and the "
                f"shrinkage add? L1 raw {s(l1['raw'], 4)} → corrected {s(l1['corrected'], 4)} → shrunk "
                f"{s(l1['shrunk'], 4)} (chain {s(l1['chain'], 4)}, profile curve {s(l1['profile'], 4)}); censoring mean "
                f"{s(100 * e['censoring_mean'], 2)} pts, max {s(100 * e['censoring_max'], 2)} pts; κ {s(e['kappa'])}"
                + (" at the grid edge" if at_edge else ""))
    ek += [("CURVE: readable + unreadable = scope", e["readable"] + len(e["unreadable"]) == e["stores"]),
           ("CURVE: profile counts = scope", sum(e["profile"].values()) == e["stores"]),
           ("CURVE: profile × shift total = readable", sum(map(sum, e["profile_shift"]["values"])) == e["readable"]),
           ("CURVE: the chosen κ is in the grid", e["kappa"] in grid),
           ("CURVE: the smallest of the κ table is the chosen one",
            not tab or min(tab, key=lambda r: (round(r["l1"], 12), r["kappa"]))["kappa"] == e["kappa"]),
           ("CURVE: the pool line row = the main L1", abs(line["pool"]["refereed_corrected"] - l1["corrected"]) < 1e-12)]


def design_section(v, ek) -> None:
    t = A(v)["design"]
    sub("design per arm (path 0; mismatch = expected shortfall in units, against the store curve, weighted by "
        "shipped packs)")
    rows = []
    for arm in analysis.DESIGN_ARMS:
        r = t[arm]
        rows.append([arm_name(arm), f"{r['pack_units']}-unit K {r['K']}",
                     " · ".join(f"{d} ({s(r['pattern_stores'][d])})" for d in r["patterns"]),
                     s(r["total_mismatch"], 1), s(r["per_pack"], 4),
                     "not searched" if r["K"] == "fixed" else "proven" if r["is_optimal"] else "unproven",
                     r["method"], "fits" if r["dc_feasible"] else "exceeds", r["same"] or ""])
    _table(["arm", "", "patterns (stores)", "mismatch", "per pack", "optimal", "method", "DC", "same arm"], rows)
    for arm in ("p2", "p3_12"):
        sub(f"{arm_name(arm)}: profile × pattern (stores)")
        _crosstab(t[arm]["profile_pattern"], "profile \\ pattern")
        print("  the pattern's share of shipped packs: " + " · ".join(f"{d} {y(x)}"
                                                                     for d, x in t[arm]["pattern_weight"].items()))
    sub("distance of the size share shipped to the stores (without runs; mean L1 weighted by shipped packs)")
    _table(["arm", "to the true share (with referee)", "to the estimated curve (without referee)"],
           [[arm_name("validation" if k == "lumoda" else k), s(t[k]["shipped_true_l1"], 4), s(t[k]["shipped_curve_l1"], 4)]
            for k in ("lumoda", *analysis.DESIGN_ARMS)])
    d = A(v)["dc"]
    sub("DC constraint: two definitions (Ruling R16; NARRATIVE ASSUMPTIONS)")
    print(f"  first-order units (known at the decision) {' / '.join(s(x) for x in d['initial_order'])}; net of defects "
          f"{' / '.join(s(x) for x in d['net_of_defects'])}")
    for a, r in d["share"].items():
        print(f"  {a}-unit DC share (DC ÷ the arm's shipped units): order {' / '.join(s(x, 4) for x in r['order'])} · "
              f"net of defects {' / '.join(s(x, 4) for x in r['net_of_defects'])}")
    limit = d["share"]["7"]["net_of_defects"][0]
    if abs(limit * 7 - 1) < 1e-3:
        b1 = min(int(p.split("-")[0]) for k in analysis.DESIGN_ARMS if t[k]["pack_units"] == 7 for p in t[k]["patterns"])
        print(f"  in the 7-unit pack size 1 sits exactly at the limit of the DC net of defects (share {s(limit, 4)} ≈ "
              f"1/7); in the 7-unit designs' patterns size 1 is at least {s(b1)}"
              + (": the load equals the DC" if b1 == 1 else ""))
    same = d["design_same"]
    every = all(r["both_definitions"] for r in same.values())
    print("  the design is the same under both definitions: "
          + " · ".join(f"{k} {'yes' if r['both_definitions'] else 'no'}" for k, r in same.items())
          + ("; the DC definition does not change the design in this data" if every else ""))
    print("  pre-check (per option, DC net of defects; before the run): " + " · ".join(
        f"{k} {s(R(v, k)['pre_check']['options'])}/{s(R(v, k)['pre_check']['checked_options'])} options exceed"
        for k in analysis.DESIGN_ARMS))
    for arm in analysis.DESIGN_ARMS:
        e = R(v, arm)
        ek.append((f"DESIGN: game.json's {arm} record = today's design (patterns, assignment)",
                   e["patterns"] == t[arm]["patterns"] and e.get("assignment") == t[arm]["assignment"]))
        ek.append((f"DESIGN: no option of {arm} exceeds in the pre-check", e["pre_check"]["options"] == 0))
    ek += [("DESIGN: pattern store counts = scope", all(sum(t[k]["pattern_stores"].values()) == A(v)["curve"]["stores"]
                                                       for k in analysis.DESIGN_ARMS)),
           ("DESIGN: the designs fit the DC", all(t[k]["dc_feasible"] for k in analysis.DESIGN_ARMS))]


def arms_section(v, ek) -> None:
    arms = list(game.PATH0_ARMS)
    print("The arms ship Lumoda's number of shipped packs (spec §0/5, §0/11; in the 12-unit arms a unit conversion); "
          "only the pack's size content changes. Same goods are checked per arm in CONSERVATION. The headline metrics "
          "are the first weeks (spec §0/12).")
    sub("path 0: headline metrics (first 4 weeks: availability, size loss share, broken sets; Ruling R19) and "
        "season-long metrics")
    _compare_table(v, arms)
    ref = R(v, "validation").get("initial_allocation")
    if ref is not None:
        reproduces = ref["matching"] == ref["compared"] and not ref["differing"]
        print(f"  the validation arm {'reproduces' if reproduces else 'does not reproduce'} Initial allocation's "
              f"Lumoda run: metrics equal {s(ref['matching'])}/{s(ref['compared'])}"
              + (f" (differing: {', '.join(ref['differing'])})" if ref["differing"] else ""))
    for arm in arms:
        e = R(v, arm)
        if e.get("same"):
            print(f"  {arm_name(arm)}: the same patterns and assignment as {arm_name(e['same'])}, the same run "
                  f"({e['same']})")
    sub("difference from Lumoda (arm − Lumoda; percentages in points, two decimals and once rounded to one decimal)")
    for arm in arms[1:]:
        if R(v, arm).get("same"):
            continue
        print(f"  {arm_name(arm)}: {_diff_line(v, 'validation', arm)}")
    sub("first size to sell out (in the cells where a size sold out, the distribution of the size whose shelf emptied "
        "first after arrival; size 1 → 5)")
    for arm in arms:
        if R(v, arm).get("same"):
            continue
        o = M(v, arm)
        top = most_frequent_first_sold_out(o)
        print(f"  {arm_name(arm)}: " + " / ".join(pct(o[f"first_sold_out_size_{i}"], 1) for i in range(1, 6))
              + f" · most often size {top} · cells with at least one size sold out {pct(o['sold_out_cell_pct'], 1)}")
    sub("left in the DC (five-size options; the share actually left in the DC after the initial allocation, size 1 → 5)")
    for arm in arms:
        if not R(v, arm).get("same"):
            o = M(v, arm)
            print(f"  {arm_name(arm)}: " + " / ".join(pct(o.get(f"left_in_dc_size_{i}"), 1) for i in range(1, 6)))
    lu, p2 = M(v, "validation"), M(v, "p2")
    d4 = diff(lu["availability_first4"], p2["availability_first4"], 2)
    ds = diff(lu["availability"], p2["availability"], 2)
    print(f"  P2 − Lumoda availability: first 4 weeks {signed(d4, 2)} pts, season-long {signed(ds, 2)} pts"
          + ("; the gain is large in the first weeks and narrows over the season" if d4 > 0 and ds < d4 else ""))
    sub("goods and clipping (same goods: in the 7-unit arms the units shipped per store × option are Lumoda's; in the "
        "12- and 14-unit arms approximately, in brackets the total unit difference)")
    _table(["arm", "initial allocation units", "replenishment units", "clipped units", "clipped options", "same goods"],
           [[arm_name(k), s(M(v, k)["initial_allocation_units"]), s(M(v, k)["replenishment_units"]),
             s(M(v, k)["clipped_units"]), s(M(v, k).get("clipped_options", 0)), same_goods_text(R(v, k))]
            for k in arms])


def same_goods_text(e: dict) -> str:
    """In a 7-unit arm `same_goods` (yes / no); in the 12- and 14-unit arms "approx. (±N units)": the units are
    converted to packs per store × option, not exactly the same goods (the difference in `conversion`)."""
    if e["same_goods"] is None:
        return "—"
    if e["pack_units"] == constants.PACK_UNITS:
        return "yes" if e["same_goods"] else "no"
    return f"approx. ({signed(e['conversion']['diff_units'])} units)"


def _path_values(v, arm: str, metric: str) -> list[float]:
    return [M(v, name_(p, arm))[metric] for p in paths(v)]


def path_diffs(a: list, c: list, decimals: int) -> dict:
    """a − c per path (from the printed values), its median and the counts by direction."""
    f = [diff(cc, aa, decimals) for aa, cc in zip(a, c)]
    return {"diffs": f, "median": shown(statistics.median(f), decimals), "positive": sum(x > 0 for x in f),
            "negative": sum(x < 0 for x in f), "n": len(f)}


def paths_section(v, ek) -> None:
    ps = paths(v)
    info = v.game.get("paths", {})
    print(f"{s(len(ps))} demand paths (the Initial allocation pattern): path 0 the published world, path p > 0 another "
          "customer flow in the same world; on every path the curve, the profiles, κ and the designs are learnt again "
          "from that path's published tables.")
    for p in ps:
        g = info.get(str(p), {})
        cv = g.get("curve", {})
        lo = R(v, name_(p, "validation"))
        print(f"  path {p}: demand seed {lo.get('demand_seed') if lo.get('demand_seed') is not None else 'published'} · κ "
              f"{s(cv.get('kappa'))} · profile " + " · ".join(f"{a} {s(n)}" for a, n in (cv.get("profile") or {}).items())
              + f" · ns {s((g.get('ns') or {}).get('packs'))} packs · P2 patterns "
              f"{patterns_text(R(v, name_(p, 'p2'))['patterns'])}"
              + f" · P3 12-unit {patterns_text(R(v, name_(p, 'p3_12'))['patterns'])}")
    arms = list(game.PATH_ARMS)
    metrics = METRICS + (("lost_sales_rate", "lost"),)
    for metric, head in metrics:
        n = FORMAT[metric][1]
        sub(f"{head} (path {' · '.join(map(str, ps))}; min / median / max from the printed values)")
        for k in arms:
            pv = [shown(x, n) for x in _path_values(v, k, metric)]
            print(f"  {arm_name(k):<22}" + " · ".join(s(x, n) for x in pv)
                  + f"  | min {s(min(pv), n)} · median {s(statistics.median(pv), n)} · max {s(max(pv), n)}")
    sub(f"ahead on how many paths (k/{s(len(ps))}; higher availability, STR, gross profit and lower size loss, broken "
        "sets, leftover, lost are ahead; median difference from the printed values)")
    for a, c in PATH_COMPARISONS:
        part = []
        for metric, head in metrics:
            n = FORMAT[metric][1]
            f = path_diffs(_path_values(v, a, metric), _path_values(v, c, metric), n)
            ahead = f["positive"] if HIGHER_IS_BETTER[metric] else f["negative"]
            part.append(f"{head} {ahead}/{f['n']} (median {signed(f['median'], n)})")
        print(f"  {arm_name(a)} − {arm_name(c)}: " + " · ".join(part))
    sub("difference in the percentage metrics, one decimal (the two-decimal differences and the median rounded once)")
    for a, c in PATH_COMPARISONS:
        for metric, head in metrics:
            if FORMAT[metric][0] != "y":
                continue
            f = path_diffs(_path_values(v, a, metric), _path_values(v, c, metric), 2)
            print(f"  {arm_name(a)} − {arm_name(c)} {head}: " + " · ".join(signed(one_decimal(x), 1) for x in f["diffs"])
                  + f" | median {signed(one_decimal(f['median']), 1)}")
    for p in ps:
        dg = R(v, name_(p, "validation")).get("initial_allocation")
        ek.append((f"PATHS: path {p} validation arm = Initial allocation's Lumoda (metrics equal)",
                   v.scale != "full" or (dg is not None and dg["matching"] == dg["compared"] and not dg["differing"])))
    seeds = [R(v, name_(p, "validation")).get("demand_seed") for p in ps]
    ek += [("PATHS: the demand seeds differ", len(set(map(str, seeds))) == len(ps)),
           ("PATHS: Lumoda's demand differs from path to path",
            len({M(v, name_(p, "validation"))["demand_units"] for p in ps}) == len(ps))]


def k_curve_section(v, ek) -> None:
    kc = A(v)["k_curve"]
    print("K curve without runs (design mismatch: expected shortfall per pack, against the store curve; `same`: a "
          "smaller K giving the same patterns and assignment, no separate run needed). The cost of a pack type is not "
          "given: the curve is left to the reader.")
    _table(["pack", "K", "patterns", "per pack", "optimal", "same"],
           [[f"{r['units']}-unit", str(r["K"]), patterns_text(r["patterns"]), s(r["per_pack"], 4),
             "" if r["is_optimal"] is None else ("proven" if r["is_optimal"] else "unproven"),
             "" if r["same"] is None else f"K = {r['same']}"] for r in kc])
    metrics = HEADLINE + (("gross_profit_try", "gross profit TRY"),)
    for a in (7, 12):
        sub(f"{a}-unit: metrics per K (the arm run or its twin with the same design; Lumoda the 7-unit starting point)")
        rows = [] if a != 7 else [["Lumoda", "validation"] + [fmt(m, M(v, "validation")[m]) for m, _ in metrics]]
        for K_ in (*constants.K_LIST, "store"):
            arm, k_ = k_run(v, a, K_)
            if arm is None:
                rows.append([f"K = {K_}", "not run"] + ["—"] * len(metrics))
            else:
                label = arm if k_ == K_ else f"{arm} (same as K = {k_})"
                rows.append([f"K = {K_}", label] + [fmt(m, M(v, arm)[m]) for m, _ in metrics])
        _table(["K", "run"] + [h for _, h in metrics], rows)
    k1, k2 = k_run(v, 7, 1)[0], k_run(v, 7, 2)[0]
    saturates7 = all(k_run(v, 7, K_)[1] == 2 for K_ in (3, 4, "store"))
    saturates12 = all(k_run(v, 12, K_)[1] == 3 for K_ in (4, "store"))
    lu = M(v, "validation")
    print(f"  7-unit incremental gain: Lumoda → K = 1 {_diff_line(v, 'validation', k1, metrics)}")
    print(f"  7-unit incremental gain: K = 1 → K = 2 {_diff_line(v, k1, k2, metrics)}")
    if saturates7:
        print(f"  in the 7-unit pack K = 3, 4 and store-specific give the same patterns and assignment as K = 2: the gain "
              f"saturates at K = 2 (7 units with core sizes ≥ 1 give {s(A(v)['pack']['candidates_7'])} candidate patterns)")
    p1_12, p3_12 = k_run(v, 12, 1)[0], k_run(v, 12, 3)[0]
    if p1_12 and p3_12:
        print(f"  12-unit: K = 1 → K = 3 {_diff_line(v, p1_12, p3_12, metrics)}")
    if saturates12:
        print("  in the 12-unit pack K = 4 and store-specific give the same patterns and assignment as K = 3")
    o2 = M(v, k2)
    question(4, "What does each number of pack types gain, and in which metric? 7-unit K = 2 − Lumoda: " + " · ".join(
        f"{h} {fmt_diff(m, lu[m], o2[m])}" for m, h in metrics)
        + ("; K ≥ 2 the same design (saturation at K = 2)" if saturates7 else "")
        + ("; 12-unit K = 3 − Lumoda: " + " · ".join(f"{h} {fmt_diff(m, lu[m], M(v, p3_12)[m])}" for m, h in metrics)
           if p3_12 else ""))
    oc = A(v)["oracle"]
    sub("store-specific pack and the oracle (how far ahead is reading correctly; Ruling R15: the oracle is not run)")
    pm7 = k_run(v, 7, "store")
    pm12 = k_run(v, 12, "store")
    for a, pm in ((7, pm7), (12, pm12)):
        print(f"  {a}-unit store-specific pack: " + (f"the same patterns and assignment as K = {pm[1]} ({pm[0]})"
                                                     if pm[1] != "store" else f"a design of its own ({pm[0] or 'not run'})"))
    print(f"  oracle (P2's patterns assigned by the true size share): profile ARI {s(oc['ari'], 3)} "
          f"({s(oc['ari_stores'])} readable stores); assignment {'the same' if oc['same_assignment'] else 'different'}"
          + ("" if oc["same_assignment"] else
             f": {', '.join(oc['differing_stores'])} (share of shipped packs {y(oc['differing_weight_share'])})"))
    for m, r in oc["differing"].items():
        print(f"    {m}: design {r['design']} (curve source {r['source']}), oracle {r['oracle']}")
    md, mo = oc["mismatch_true_design"], oc["mismatch_true_oracle"]
    q = ratio(mo, md, 1, 1)
    print(f"  mismatch against the true share (expected shortfall in units): P2's assignment {s(md, 1)}, oracle "
          f"{s(mo, 1)} ({y(q - 1 if q is not None else None)}); L1 of the shipped share from the truth P2 "
          f"{s(A(v)['design']['p2']['shipped_true_l1'], 4)}, oracle {s(oc['shipped_true_l1_oracle'], 4)}")
    question(5, "What is left between a store-specific pack (the upper bound) and 3 pack types; how far ahead is reading "
                "correctly? "
                + ("7-unit store-specific = K = 2" if pm7[1] == 2 else f"7-unit store-specific {pm7[0]}")
                + ("; 12-unit store-specific = K = 3 (P3)" if pm12[1] == 3 else "")
                + (f"; the oracle changes the assignment only at this store: {', '.join(oc['differing_stores'])} (share of "
                   f"shipped packs {y(oc['differing_weight_share'])}), mismatch against the true share {s(md, 1)} → "
                   f"{s(mo, 1)}" if not oc["same_assignment"] else "; the oracle does not change the assignment"))
    ek += [("K CURVE: 7-unit mismatch does not grow with K", all(
        k_row(v, 7, a)["total_mismatch"] >= k_row(v, 7, c)["total_mismatch"] - 1e-9
        for a, c in ((1, 2), (2, 3), (3, 4)))),
           ("K CURVE: K = 1 no worse than Lumoda", k_row(v, 7, 1)["total_mismatch"]
            <= k_row(v, 7, "lumoda")["total_mismatch"] + 1e-9),
           ("K CURVE: the run arms' patterns = the K curve row", all(
               R(v, arm)["patterns"] == k_row(v, a, k)["patterns"] for (k, a), arm in scenarios.ARMS.items()))]


def ablation_section(v, ek) -> None:
    sub("pack size: 12-unit (same goods approximately: the units shipped to store × option converted to 12-unit packs)")
    arms = ["validation", "p1", "p2", "p1_14", "p1_12", "p2_12", "p3_12"]
    _compare_table(v, arms)
    d12 = A(v)["dc"]["share"]["12"]["net_of_defects"][0]
    if 2 / 12 > d12:
        print(f"  Lumoda's pack (1-2-2-1-1) has no 12-unit counterpart: at size 1 the 12-unit DC share is {s(d12, 4)}, a "
              f"proportional 12-unit pattern asks size 1 for 2/12 = {s(2 / 12, 4)} and exceeds the DC (Ruling R22); "
              "instead P1 doubled, the 14-unit 2-2-4-4-2, tests the same size shares in a larger pack")
    p14 = R(v, "p1_14")
    d = p14.get("conversion")
    if not d:
        raise Missing("p1_14 conversion record")
    print(f"  P1 14-unit conversion (rounding down): Lumoda {s(d['lumoda_units'])} units → {s(d['arm_units'])} units "
          f"(diff {signed(d['diff_units'])}); cells down to 0 packs {s(d['zero_cells'])}/{s(d['cells'])}; largest "
          f"difference per option {s(d['option_max_diff'])} units (limit {s(d['option_diff_limit'])}: rounding down)")
    sub("same goods approximately: the units shipped in a store × option cell, against Lumoda (path 0; the arm's "
        "conservation record)")
    k12 = [k for k in ("p1_12", "p2_12", "p3_12", "pm_12") if R(v, k)["pack_units"] == 12]
    if any(R(v, k)["conservation"] != R(v, k12[0])["conservation"] for k in k12):
        raise AssertionError("the conservation records of the 12-unit arms differ (the same ns is expected)")
    for label, kr in (("12-unit arms (same conversion)", R(v, k12[0])["conservation"]), ("P1 14-unit", p14["conservation"])):
        print(f"  {label}: units differ in {s(kr['diff_cells'])}/{s(kr['cells'])} cells, Σ|diff| {s(kr['diff_units'])} "
              f"units, net {signed(kr['net_diff_units'])} units (net difference = conversion difference; units move "
              "between stores)")
    sub("decomposition (Ruling R22): pack size ↔ content resolution")
    for a, c, label in (("p1", "p1_14", "pack size alone (same content): P1 14-unit − P1"),
                        ("p1", "p1_12", "content resolution + size: P1 12-unit − P1"),
                        ("p1_12", "p3_12", "pack types at 12 units: P3 12-unit − P1 12-unit")):
        print(f"  {label}: {_diff_line(v, a, c)}")
    dn = R(v, "p3_12")["conversion"]
    print(f"  conversion: Lumoda {s(dn['lumoda_units'])} units → 12-unit arm {s(dn['arm_units'])} units (diff "
          f"{signed(dn['diff_units'])}); cells down to 0 packs {s(dn['zero_cells'])}/{s(dn['cells'])}; "
          f"{s(dn['options'])} options, largest difference per option {s(dn['option_max_diff'])} units (limit "
          f"{s(dn['option_diff_limit'])}: the option total to the nearest whole pack)")
    print(f"  P1 12-unit − P1 7-unit: {_diff_line(v, 'p1', 'p1_12')}")
    print(f"  P3 12-unit − P2 7-unit: {_diff_line(v, 'p2', 'p3_12')}")
    t = A(v)["design"]
    p3, p2 = M(v, "p3_12"), M(v, "p2")
    d4 = diff(p2["availability_first4"], p3["availability_first4"], 2)
    question(6, f"What does pack size (7 → 12) change? 12-unit pack pattern count {len(t['p3_12']['patterns'])} "
                f"({patterns_text(t['p3_12']['patterns'])}), 7-unit {len(t['p2']['patterns'])}; P3 12-unit − P2 7-unit: "
                + " · ".join(f"{h} {fmt_diff(m, p2[m], p3[m])}" for m, h in METRICS)
                + f"; unit difference {signed(dn['diff_units'])} (same goods approximately); size alone (P1 14-unit − P1): "
                + " · ".join(f"{h} {fmt_diff(m, M(v, 'p1')[m], M(v, 'p1_14')[m])}" for m, h in HEADLINE)
                + "; content resolution + size (P1 12-unit − P1): "
                + " · ".join(f"{h} {fmt_diff(m, M(v, 'p1')[m], M(v, 'p1_12')[m])}" for m, h in HEADLINE)
                + ("" if d4 else "; first 4 weeks availability the same"))
    sub("curve without the censoring correction (P2 raw)")
    h = R(v, "p2_raw")
    a = A(v)["curve"]["raw_corrected_l1"]
    if h.get("same") == "p2" and t["p2_raw"]["same"] == "p2":
        print(f"  P2 designed on the raw curve has the same patterns and assignment as P2 designed on the corrected curve: "
              f"the censoring correction does not change the 7-unit design (raw ↔ corrected curve L1 mean "
              f"{s(a['mean'], 4)}, max {s(a['max'], 4)})")
    else:
        print(f"  P2 raw: {patterns_text(h['patterns'])}; P2 raw − P2: {_diff_line(v, 'p2', 'p2_raw')}")
    ek += [("ABLATION: the 12-unit arms' conversion is the same (the same ns)",
            all(R(v, k)["conversion"] == dn for k in ("p1_12", "p2_12"))),
           ("ABLATION: P1 14-unit is P1 doubled (the same size shares)",
            R(v, "p1_14")["patterns"] == ["-".join(str(2 * int(x)) for x in R(v, "p1")["patterns"][0].split("-"))])]


def clustering_section(v, ek) -> None:
    km = v.clusters
    if km is None:
        raise Missing("clusters.json")
    e = A(v)["curve"]
    t = A(v)["design"]["p2"]
    profile = e["profile_store"]
    ml = dict(km["ml"]["label"])
    ml |= km["ml"].get("new_store", {}).get("assignment", {})
    common = ordering.sort_values((m for m in profile if m in ml), "store_id")
    print(f"  Store clustering's sales-mix clusters (clusters.json, recommendation {km['ml']['family']} "
          f"{km['ml']['method']} k = {km['ml']['k']}; new stores by 5-NN assignment) against the size profiles, "
          f"{s(len(common))} common stores")
    rows = ordering.sort_values({profile[m] for m in common}, "profile")
    columns = sorted({ml[m] for m in common})
    values = [[sum(1 for m in common if profile[m] == p and ml[m] == c) for c in columns] for p in rows]
    _crosstab({"rows": rows, "columns": columns, "values": values}, "profile \\ sales cluster")
    r = ari([profile[m] for m in common], [ml[m] for m in common])
    independent = abs(r) < INDEPENDENT_ARI
    print(f"  ARI (size profile ↔ sales cluster) {s(r, 3)}"
          + (": the two axes are independent (the NARRATIVE ASSUMPTIONS threshold)" if independent else ""))
    print("  P2's pattern follows the profile: " + " · ".join(
        f"{p} → " + "/".join(c for c, n in zip(t["profile_pattern"]["columns"], row) if n)
        for p, row in zip(t["profile_pattern"]["rows"], t["profile_pattern"]["values"])))
    question(3, f"Into how many size profiles do the stores fall; are these profiles independent of the sales-mix "
                f"clusters? {len(e['profile'])} profiles (" + " · ".join(f"{p} {s(n)}" for p, n in e["profile"].items())
                + f"); ARI against the sales clusters {s(r, 3)}" + (" (independent)" if independent else ""))
    ek.append(("CLUSTERING: the clusters cover every store of the scope (clusters.json ↔ analysis)",
               len(common) == e["stores"]))


def _scene(h: dict, label: str) -> None:
    for role, shifted in (("large", "shifted large"), ("small", "shifted small")):
        r = h[role]
        card = h.get("stores", {}).get(r["store"], {})
        whose = "Ali's" if r["istanbul"] else "Veli's"
        print(f"  {label} {shifted}: {r['store']} {card.get('name', '')} ({card.get('city', '')}, {card.get('region', '')}, "
              f"{card.get('type', '')}, {s(card.get('area_sqm'))} m²; {whose}); profile {r['profile']}, curve "
              f"{shares_text(r['curve'])}")
        print(f"    option {r['option']} ({r['season']}, {r['size_set']}): arrival {r['arrival']}, {s(r['packs'])} packs "
              f"{r['pattern']} ({s(sum(x['received'] for x in r['sizes']))} units); sales in the first "
              f"{s(h['window_weeks'])} weeks {s(r['sales'])}")
        _table(["size", "received", "sales", "sold-out week", "days off shelf", "left"],
               [[f"{x['size_order']} ({x['size']})", s(x["received"]), s(x["sales"]),
                 "—" if x["sold_out_week"] is None else s(x["sold_out_week"]), s(x["empty_days"]), s(x["left"])]
                for x in r["sizes"]])
    check = h.get("check")
    if check:
        print("    referee (check only; \"in reality\" in the article): hidden shift " + " · ".join(
            f"{m} {signed(k)}" for m, k in check["shift"].items())
              + f"; large +1 {'yes' if check['large'] else 'no'}, small −1 {'yes' if check['small'] else 'no'}")
    print(f"    step {h['step']}; roles {h['roles']}; relaxed: {'; '.join(h['relaxed']) or 'none'}; scenes rejected in "
          f"the check {h['rejected']}")


def story_section(v, ek) -> None:
    h = v.story
    if h is None:
        raise Missing("story.json")
    print("  ladder (spec §6): in a large-profile Anatolian store (Veli) sizes 4 and 5 sell out in the first weeks "
          "before the other sizes, size 1 stays on the shelf; in a small-profile Istanbul store (Ali) the reverse; both "
          "get the same 1-2-2-1-1 pack (from the shipment table); data published before the decision")
    print(f"  chain curve {shares_text(h['chain'])}")
    _scene(h, "SCENE")
    print(f"  the selection without the referee gives the same scene: {'yes' if h.get('unrefereed_same') else 'no'}")
    fc = h.get("first_condition") or {}
    wo = fc.get("without")
    print("  the condition \"the target sizes sell out before the other sizes\" was added after the results were seen "
          f"(not in the first design; the chosen scene is step {h['step']}); without it: "
          + ("no scene" if wo is None else
             f"large {wo['large']} ({wo['option_large']}), small {wo['small']} ({wo['option_small']}), step {wo['step']}"
             + (" (the same scene)" if fc.get("same") else " (another scene)")))
    if h.get("alternative"):
        _scene(h["alternative"], "ALTERNATIVE")
    lumoda = "-".join(map(str, constants.LUMODA_PACK))
    pr = A(v)["curve"]["profile_store"]
    for role in ("large", "small"):
        r = h[role]
        ek += [(f"STORY: Lumoda's pack to the {role} store", r["pattern"] == lumoda),
               (f"STORY: {role} received = packs × pattern",
                [x["received"] for x in r["sizes"]] == [r["packs"] * k for k in constants.LUMODA_PACK]),
               (f"STORY: {role} profile the same as the analysis curve's", pr.get(r["store"]) == r["profile"] == role)]
    ek.append(("STORY: the same decision day", h["decision_day"] == A(v)["data"]["decision_day"]))
    if h.get("check") is not None:
        ek.append(("STORY: the referee confirmed", h["check"]["large"] and h["check"]["small"]))


def demo_section(v, ek) -> None:
    res = scenarios.results(v.game, A(v))
    miss = scenarios.missing(A(v)["k_curve"])
    print(f"  {len(res)} combinations: number of pack types {{{', '.join(str(k) for k in scenarios.PACK_TYPES)}}} × pack "
          f"size {{7, 12}}; cards first 4 weeks availability, size loss share, broken sets (one decimal: the "
          "two-decimal value rounded once), gross profit")
    _table(["combination", "first 4 wk avail.", "first 4 wk size loss", "first 4 wk broken sets", "gross profit TRY",
            "run", "patterns"],
           [[a, pct(r["summary"]["availability_first4"], 1), pct(r["summary"]["size_loss_share_first4"], 1),
             pct(r["summary"]["broken_pair_share_pct_first4"], 1), s(r["summary"]["gross_profit_try"]),
             r["rows"][0]["run"] + (f" (same as {r['rows'][0]['same']})" if r["rows"][0]["same"] else ""),
             " · ".join(f"{x['pattern']} ({x['stores']})" for x in r["rows"])] for a, r in res.items()])
    if miss:
        print(f"  combinations missing from the file (no run and no twin with the same design): {', '.join(miss)}")
    ek.append(("DEMO: every combination of the interface has a result", not miss and len(res) == len(scenarios.PACK_TYPES)
               * len(scenarios.PACK_SIZES)))
    file = v.demo_file
    if file is None or file != scenarios.build_content(v.game, A(v)):
        if not v.draft:
            raise AssertionError("DEMO: the site file is not the same as scenarios.build_content()")
        print("  [missing: the demo file is not up to date]")
    else:
        print(f"  site file {scenarios.TARGET.name}: version {file['version']} (a digest of the content)")
    if v.demo_bytes is not None or not v.draft:
        ek.append(("DEMO: the site file within budget", v.demo_bytes is not None and v.demo_bytes < scenarios.BUDGET))


def narrative_section(v, ek) -> None:
    print("Values set for the narrative, not from the data, and definitions (assumptions; the articles do not present "
          "them as exact numbers):")
    for key, value in NARRATIVE_ASSUMPTIONS.items():
        print(f"  {key}: {value}")


def conservation_section(v, ek) -> None:
    dg = R(v, "validation")
    ref = dg.get("initial_allocation")
    if v.scale == "full":
        ek.append(("validation arm = Initial allocation's Lumoda (path 0, every metric equal)",
                   ref is not None and ref["matching"] == ref["compared"] and not ref["differing"]))
        ia = A(v).get("initial_allocation") or {}
        ek.append(("the keys of Initial allocation's Lumoda runs are unchanged and in the cache (5 paths)",
                   len(ia) == constants.PATH_COUNT and all(r["key_same"] and r["in_cache"] for r in ia.values())))
    for p in paths(v):
        for arm in game.PATH0_ARMS if p == 0 else game.PATH_ARMS:
            if arm == "validation":
                continue
            name = name_(p, arm)
            e = R(v, name)
            o = e["metrics"]
            ek.append((f"{name}: clipping 0 (units and options)", o["clipped_units"] == 0 and o.get("clipped_options", 0) == 0))
            if e["pack_units"] != constants.PACK_UNITS:
                d = e.get("conversion") or {}
                ek += [(f"{name}: shipped-unit difference = conversion difference (ns × pack units)",
                        bool(d) and e["conservation"]["net_diff_units"] == d["diff_units"]),
                       (f"{name}: the per-option difference of the conversion within the limit",
                        bool(d) and d["option_max_diff"] <= d["option_diff_limit"])]
            else:
                ek.append((f"{name}: same goods", e["same_goods"] is True))
                lp = M(v, name_(p, "validation"))
                ek += [(f"{name}: units shipped per pair = Lumoda's", e["conservation"]["diff_units"] == 0
                        and e["conservation"]["diff_cells"] == 0),
                       (f"{name}: initial allocation units = Lumoda's",
                        o["initial_allocation_units"] == lp["initial_allocation_units"])]
    ek.append(("analysis.json from this game.json's Lumoda run", A(v)["lumoda_key"] == dg["key"]))
    n = conservation(ek)
    print(f"  {s(n)} checks held: the validation arm (Initial allocation's Lumoda), clipping (every arm, every path), "
          "same goods (7-unit arms), shipped-unit difference = conversion difference and the option limit (12- and "
          "14-unit arms), Initial allocation keys,")
    print("  design records, K curve, story, demo combinations and the site file, data counts.")
    print(f"  game.json records with today's measure code ({game.measure_code()[:12]}); analysis.json "
          f"{A(v)['code'][:12]}; story.json {(v.story or {}).get('code', '—')[:12]}.")


SECTIONS = [
    ("DATA", data_section), ("PACK", pack_section), ("CURVE", curve_section), ("DESIGN", design_section),
    ("ARMS", arms_section), ("PATHS", paths_section), ("K CURVE", k_curve_section), ("ABLATION", ablation_section),
    ("CLUSTERING CROSSTAB", clustering_section), ("STORY", story_section), ("DEMO", demo_section),
    ("NARRATIVE ASSUMPTIONS", narrative_section), ("CONSERVATION", conservation_section),
]


def body(v) -> None:
    """Every section in order; conservation last (if it fails, AssertionError). In a draft a section that gives
    `Missing` is skipped."""
    print("Size and pack — v4 report. Source: output/game.json (python -m size_and_pack.game grid), output/analysis.json, "
          f"output/story.json, Store clustering clusters.json, site/src/data/scenarios/{scenarios.TARGET.name}.")
    ek: list = []
    skipped = []
    for name, f in SECTIONS:
        heading(name)
        try:
            f(v, ek)
        except Missing as e:
            if not v.draft:
                raise
            print(f"  [missing: {'; '.join(e.what)}]")
            skipped.append(name)
    if v.draft:
        print(f"\nDRAFT: {s(len(v.missing))} missing or stale inputs, {s(len(skipped))} sections skipped (this output "
              "cannot be a source for the articles):")
        for e in v.missing:
            print(f"  {e}")
        if "CONSERVATION" in skipped:
            return
    conservation(ek)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="report.py", description=__doc__.split("\n")[0])
    p.add_argument("--draft", action="store_true", help="a format check with stale or missing inputs (exit 2)")
    p.add_argument("--small", action="store_true", help="the SMALL scale's outputs (output/small/; exit 2)")
    a = p.parse_args(argv)
    try:
        v = prepare(small=a.small, draft=a.draft)
    except Missing as e:
        print("Missing:\n  " + "\n  ".join(e.what), file=sys.stderr)
        return 1
    code, text = buffered(lambda: body(v))
    if code:
        return code
    sys.stdout.write(text)
    return 2 if v.draft else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
