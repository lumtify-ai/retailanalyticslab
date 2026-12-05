"""EVERY published number of the Broken-size transfer series (6 articles, `/transfer/broken-size-transfer/`) and
the Broken sizes and slow-moving stock series (2 articles, `/business-intelligence/broken-sizes-and-slow-moving-stock/`)
is printed from here (v4).

    cd cases\\broken-sizes
    set PYTHONIOENCODING=utf-8
    ..\\..\\.venv\\Scripts\\python -m broken_sizes.game grid --block all        # 47 FULL runs and the plans
    ..\\..\\.venv\\Scripts\\python -m broken_sizes.game measure                 # output/game.json (measurement, forecast)
    ..\\..\\.venv\\Scripts\\python analysis.py                                  # output/analysis.json (no runs)
    ..\\..\\.venv\\Scripts\\python -m broken_sizes.story                        # output/story.json
    ..\\..\\.venv\\Scripts\\python scenarios.py                                 # demo JSON
    ..\\..\\.venv\\Scripts\\python report.py > output\\report.txt
    ..\\..\\.venv\\Scripts\\python report.py --draft                            # a format check with missing inputs
    ..\\..\\.venv\\Scripts\\python report.py --small                            # output/small/ (development)

Standing rule: a new number goes in here before it enters an article; the shared number check
(`..\\..\\.venv\\Scripts\\python -m retail_analytics.number_check --articles <series folder> --report
output\\report.txt`) checks that every number of the articles appears in this output. Numbers are printed in
English (comma thousands, point decimals, `12.34%`, `−0.32`). Made-up numbers are forbidden. The report prints no
calendar date and no year (days are printed as days and weeks relative to the decision day or the markdown).

Sections (`SECTIONS`, in this order). Each headline question (spec K13) is a single `QUESTION n · …` line in its
section (the answer from the printed values; the direction words from the computed value). The causal
expectations (K13) are `expectation (K13) …: HOLDS | DOES NOT HOLD` lines in their sections; only "a lower
sell-through than Block transfer" is not a line, because the two series do not measure the same thing: the
comparison is in the article.

    DATA            the published v4, the decision mornings: options, stores, SKUs, DC, stocked pairs, sales
                    (the discovery facts)
    BROKEN SIZES    Business intelligence: weekly broken sizes and broken pairs, net and gross, the narrow
                    definition; on the reference Monday by store type and size order; four seasons (AW23, SS24 the
                    previous seasons of the same type)
    SLOW STOCK      weekly non-selling and slow-moving stock (option × store x ∈ {1, 2, 3}; SKU x = 1); the slow
                    share of the broken pairs
    ELIGIBILITY     the funnel of the decision moment: stocked → broken → not in the DC → no open order → store
                    eligible
    PLAN            path 0, arm × season: moves, units, routes, receivers, donors, completed sets; where the goods
                    come from (units from full sets, emptied cells, single-unit routes); rule: completed and
                    skipped receivers; the opt family: solver status, source, gap
    PATH 0          arm × season: the broken-size gap (snapshot × scope) and its decomposition (common, sold out in
                    the arm, sold out in Lumoda), sell-through, revenue gap (window), net (package), gross profit,
                    stock; the two-season summary (the demo's numbers)
    PATHS           5 demand paths: net (medium) and the broken-size gap, ahead on k/5 paths, median
    DECOMPOSITION   S3 opt − opt_set, S4 rule − rule_28, S7 oracle − opt (net medium, broken-size gap); the overlap
                    of the opt and oracle plans (from the plan cache)
    SELL-THROUGH    the field measure and the true effect, windows, the loss at the donor (S1, S5, S6)
    MONEY           revenue gap, gross profit, cost and net with three packages (S2)
    FORECAST        the forecast's accuracy against the oracle's true demand (Ruling R27): Σ demand, WAPE, bias
    SIDE EFFECTS    replenishment, manual transfer, unmet demand, off-test revenue, continuous orders
    STORY           the scene (S8): per donor the arrival and the sales in Lumoda, the scene budget, the routes'
                    carriage
    DEMO            27 combinations, the site file
    CONSERVATION    the report's internal consistency

The report is written to a buffer first; if an internal check fails or an input is missing or old, not a single
line goes to stdout, the message goes to stderr, exit code 1 (`Missing`). Old or missing: a grid run (47) is not
in `game.json`, invalid (conservation failed or skipped), not measured with today's measurement code or with its
path's current Lumoda run; the run's cache folder is missing or its `meta.json` is not with today's case and
Initial allocation code, data, library versions; its plan is not in the plan cache with its identity or was not
built with today's decision code or (opt and oracle, path 0) the moves file is missing or does not give its
identity; a forecast-accuracy record (path × season) is old; `analysis.json` is not with today's code or not
from today's v4 file; `story.json` is not with today's code or not from this `game.json`'s runs; the demo file is
missing or not equal to `scenarios.build()`. `--draft` passes the sections relying on a missing input as
"[missing: …]" and lists them at the end (exit 2; this output cannot be a source for the articles); `--small`
reads the SMALL scale's outputs (always a draft).

**The gap rule.** Money is in million TRY: two decimals and beside it, in brackets, its one-decimal value
rounded half up once (`money`); a gap between two arms is the gap of the printed two-decimal levels
(`money_gap`); a two-season total is the two decimals of the raw total. Percentages two decimals and in
brackets one decimal (`percent`), units whole. Every one-decimal number is the two-decimal number rounded once:
one value for one quantity. "Ahead on k/5 paths" is a sign per path. The definitions are in the notes of
`broken_sizes/metrics.py` (PATH 0 on), `analysis.py` (DATA, BROKEN SIZES, SLOW STOCK, ELIGIBILITY) and
`broken_sizes/story.py`. This file reads no data and runs no simulation.
"""

import argparse
import contextlib
import io
import json
import math
import re
import statistics
import sys
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd
from initial_allocation import engine

import analysis
import scenarios
from broken_sizes import constants, game, metrics, simulation, story
from broken_sizes.plan import Plan

SEASONS = constants.TEST_SEASONS                     # AW24 the main scene first
TOTAL = "total"
SEASON_LABELS = {"AW24": "AW24 (winter)", "SS25": "SS25 (summer)", "AW23": "AW23 (previous winter)",
                 "SS24": "SS24 (previous summer)", TOTAL: "both seasons"}
LUMODA = game.LUMODA
PATH0_ARMS = ("rule", "rule_28", "opt", "opt_set", "oracle")
CONSERVATION_CONDITIONS = metrics.CONSERVATION_CONDITIONS
PACKAGES = tuple(constants.COST_PACKAGES)
PACKAGE_LABELS = {"low": "low", "medium": "medium", "high": "high"}
SNAPSHOT_LABELS = {"decision": "decision morning", "after_arrival": "first Monday after arrival",
                   "before_markdown": "last Monday before the markdown", "before_exit": "Monday before the exit (− 7)"}
SCOPE_LABELS = {"transferred_receiver": "receiver pairs", "transferred_donor": "donor pairs",
                "transferred": "transferred pairs", "all": "all stock"}
WINDOW_LABELS = {"full_price": "full price (decision → markdown)", "markdown": "markdown (markdown → exit)",
                 "outlet": "outlet (exit → + 84 days)", "total": "total"}
IDENTITY_FIELDS = {"case": "case code digest", "code": "Initial allocation code digest", "data": "v4 data fingerprint",
                   "versions": "library versions"}
FUNNEL_LABELS = {"stocked": "stocked pairs", "broken": "broken", "not_in_dc": "missing sizes not in the DC",
                 "no_open_order": "no open order either", "store_eligible": "store eligible"}
DECOMPOSITION_SNAPSHOTS = ("before_markdown", "after_arrival")
DECOMPOSITION_SCOPES = ("all", "transferred")
OVERLAP_ARMS = ("opt", "oracle")                     # path 0 plans read from the plan cache (DECOMPOSITION S7)
OVERLAP_KEYS = {"receiver_cell": (["receiver", "product_id"], "receiver cell"),
                "donor_cell": (["donor", "product_id"], "donor cell"),
                "move": (["donor", "receiver", "product_id"], "move"), "route": (["donor", "receiver"], "route")}
DECOMPOSITIONS = ((3, "opt", "opt_set", "the price of the set condition"),
                  (4, "rule", "rule_28", "the value of STD against the last 28 days"),
                  (7, "oracle", "opt", "the value of knowing the demand and the price path"))


class Missing(Exception):
    """An input the report relies on is missing or old (stderr, exit 1; in a draft the section is skipped)."""

    def __init__(self, *items: str):
        super().__init__("; ".join(items))
        self.items = list(items)


# ---------------------------------------------------------------------------
# Format (the Markdown calendar report's rules)
# ---------------------------------------------------------------------------


def _none(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _is_zero(text: str) -> bool:
    return text.lstrip("-").replace(".", "").replace(",", "").strip("0") == ""


def rnd(x, decimals: int = 0) -> float:
    """The value `s(x, decimals)` prints (half up, in decimal arithmetic)."""
    q = Decimal(1).scaleb(-decimals)
    return float(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))


def s(x, decimals: int = 0) -> str:
    """An English number: 1,234,567 · 0.55 · −3.2 (a negative that rounds to zero has no sign)."""
    if _none(x):
        return "—"
    if isinstance(x, int) and not isinstance(x, bool) and decimals == 0:
        text = f"{x:,}"
    else:
        text = f"{rnd(x, decimals):,.{decimals}f}"
    if _is_zero(text):
        text = text.lstrip("-")
    return text.replace("-", "−")


def pct(x, decimals: int = 2) -> str:
    """A percentage, x already a percentage: 65.102 → 65.10%; negative → −3.20%."""
    if _none(x):
        return "—"
    body = s(abs(float(x)), decimals)
    return ("−" if x < 0 and not _is_zero(body) else "") + body + "%"


def pct_of(x, decimals: int = 1) -> str:
    """A percentage, x a ratio: 0.123 → 12.3%."""
    return "—" if _none(x) else pct(100 * float(x), decimals)


def signed(x, decimals: int = 0) -> str:
    text = s(x, decimals)
    return text if text.startswith("−") or text == "—" or _is_zero(text) else "+" + text


def diff(a, b, decimals: int = 0) -> float:
    """b − a, both as printed with `decimals` decimals."""
    return rnd(rnd(b, decimals) - rnd(a, decimals), decimals)


def one_decimal(x2) -> float:
    """A two-decimal value rounded half up once (in decimal arithmetic)."""
    return float(Decimal(f"{float(x2):.2f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def diff1(a, b) -> float:
    """b − a, one decimal: the two-decimal gap (`diff(a, b, 2)`) rounded once."""
    return one_decimal(diff(a, b, 2))


def mtry(x) -> float:
    return float(x) / 1e6


def _m2(x2: float) -> str:
    return f"{signed(x2, 2)} TRY m ({signed(one_decimal(x2), 1)})"


def money(x) -> str:
    """A TRY gap (itself a gap or a net) in million TRY: two decimals (and one decimal rounded once)."""
    return "—" if _none(x) else _m2(rnd(mtry(x), 2))


def money_gap(a, b) -> str:
    """b − a in million TRY: the gap of the printed two-decimal levels (and that rounded once)."""
    return "—" if _none(a) or _none(b) else _m2(diff(mtry(a), mtry(b), 2))


def percent(x) -> str:
    """A ratio (0–1) as a percentage: two decimals (and one decimal rounded once)."""
    if _none(x):
        return "—"
    x2 = rnd(100 * float(x), 2)
    return f"{pct(x2, 2)} ({pct(one_decimal(x2), 1)})"


def point_gap(a, b) -> str:
    """b − a in percentage points (a, b ratios 0–1): the gap of the printed two-decimal percentages and that
    rounded once."""
    if _none(a) or _none(b):
        return "—"
    x2 = diff(100 * float(a), 100 * float(b), 2)
    return f"{signed(x2, 2)} pts ({signed(one_decimal(x2), 1)})"


def thousand_try(x) -> str:
    return "—" if _none(x) else f"{s(float(x) / 1e3, 0)} thousand TRY"


def wk(h) -> str:
    """The week number relative to the markdown week: 0, −3, +2."""
    return "0" if int(h) == 0 else signed(int(h))


def direction(x, plus: str, minus: str, same: str = "the same") -> str:
    return plus if x > 0 else minus if x < 0 else same


def holds(x: bool) -> str:
    return "HOLDS" if x else "DOES NOT HOLD"


def heading(text: str) -> None:
    print(f"\n=== {text} ===")


def sub(text: str) -> None:
    print(f"\n--- {text} ---")


def question(n: int, text: str) -> None:
    print(f"QUESTION {n} · {text}")


def _table(headers: list[str], rows: list[list[str]]) -> None:
    width = [max(len(b), *(len(r[i]) for r in rows)) if rows else len(b) for i, b in enumerate(headers)]
    print("  " + "  ".join(b.ljust(g) for b, g in zip(headers, width)))
    for r in rows:
        print("  " + "  ".join(c.ljust(g) for c, g in zip(r, width)))


def buffered(body) -> tuple[int, str]:
    """Runs `body()` with stdout buffered: (0, text), or (1, "") with the message on stderr if conservation breaks."""
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            body()
    except AssertionError as e:
        print(e, file=sys.stderr)
        return 1, ""
    except Missing as e:
        print("Missing:\n  " + "\n  ".join(e.items), file=sys.stderr)
        return 1, ""
    return 0, buffer.getvalue()


YEAR = re.compile(r"(?<![0-9A-Za-z])(?:19|20)\d{2}(?![0-9A-Za-z])")


def years(text: str) -> list[str]:
    """The years in the text (four digits 19xx / 20xx, not touching a letter or digit; season codes are not
    caught)."""
    return YEAR.findall(text)


def conservation(checks: list[tuple[str, bool]]) -> int:
    """Every check must hold; the failing ones raise AssertionError with their names. Returns the number of checks."""
    if not checks:
        raise AssertionError("conservation: no checks")
    failed = [name for name, ok in checks if not bool(ok)]
    if failed:
        raise AssertionError("conservation broken:\n  " + "\n  ".join(failed))
    return len(checks)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


@dataclass
class ReportData:
    game: dict
    analysis: dict | None
    story: dict | None
    demo_file: dict | None
    scale: str = "full"
    draft: bool = False
    demo_bytes: int | None = None
    valid: set = field(default_factory=set)              # the names of the valid arm runs
    lumoda: set = field(default_factory=set)             # the paths of the valid Lumoda runs
    plans: dict = field(default_factory=dict)            # run name → plan JSON
    moves: dict = field(default_factory=dict)            # run name → the plan's moves (OVERLAP_ARMS, path 0)
    forecast: set = field(default_factory=set)           # the valid (path, season) forecast-accuracy records
    missing: list = field(default_factory=list)
    measure_code: str = ""


def _json(path: Path) -> dict | None:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def run_identity() -> dict:
    """Today's code and data identity as a run's `meta.json` records it (`simulation.prepare`: case, code, data,
    versions)."""
    return json.loads(json.dumps({"case": simulation.case_code_digest(), "code": engine.code_digest(),
                                  "data": engine.data_fingerprint(),
                                  "versions": {p: engine._version(p) for p in engine.VERSION_PACKAGES}}))


def _meta_problem(cache: Path, name: str, key: str, identity: dict) -> str | None:
    m = Path(cache) / f"{name}_{key[:20]}" / "meta.json"
    meta = json.loads(m.read_text(encoding="utf-8")) if m.is_file() else {}
    if meta.get("key") != key:
        return f"cache: the {name} run {m.parent.name} is missing or its key differs"
    differ = [label for a, label in IDENTITY_FIELDS.items() if meta.get(a) != identity[a]]
    if differ:
        return (f"cache: the {name} run is old against today's code or data ({', '.join(differ)} differ; "
                "python -m broken_sizes.game grid)")
    return None


def _find_plan(plans: Path, r: dict, decision_code: str) -> dict | None:
    """The plan JSON with the record's identity; a plan with the same moves may stand in the cache with an old
    decision code too (same identity, another key): the one built with today's code is preferred, else the first
    (`_plan_problem` says it is old)."""
    found = None
    for path in sorted(Path(plans).glob(f"{r['arm']}_{r['season']}_p{r['path']}_*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("identity") == r.get("plan_identity"):
            if (d.get("content") or {}).get("code") == decision_code:
                return d
            found = found or d
    return found


def _plan_problem(pj: dict | None, r: dict, decision_code: str, scale: str) -> str | None:
    name = r["name"]
    if pj is None:
        return f"plan cache: the {name} plan (identity {str(r.get('plan_identity'))[:12]}) is missing"
    content = pj.get("content") or {}
    if pj.get("key") != game.plan_key(content):
        return f"plan cache: the key of the {name} plan does not match its content"
    if content.get("code") != decision_code:
        return f"plan cache: the {name} plan was not built with today's decision code (python -m broken_sizes.game grid)"
    expected = {"arm": r["arm"], "season": r["season"], "path": r["path"], "scale": scale,
                "lumoda_key": r["lumoda_key"], "pulp": game._version("pulp")}
    if any(content.get(a) != v for a, v in expected.items()):
        return f"plan cache: the input of the {name} plan (arm, season, path, scale, Lumoda, PuLP) differs from the record"
    return None


def _read_moves(plans: Path, r: dict, pj: dict) -> tuple[pd.DataFrame | None, str | None]:
    """The plan's moves from the plan cache (no world is loaded); a problem if the file is missing or does not
    give the plan's identity."""
    pq = Path(plans) / f"{r['arm']}_{r['season']}_p{r['path']}_{pj['key'][:20]}.parquet"
    if not pq.is_file():
        return None, f"plan cache: the moves file of the {r['name']} plan is missing ({pq.name})"
    h = pd.read_parquet(pq)
    if Plan(arm=r["arm"], season=r["season"], moves=h).identity != pj.get("identity"):
        return None, f"plan cache: the moves of the {r['name']} plan do not match its identity"
    return h, None


def check_runs(o: dict, scale: str, code: str, cache: Path, plans: Path, decision: dict, identity: dict
               ) -> tuple[set, set, dict, dict, list]:
    """The grid's 47 runs (module note): the valid arm runs, the valid Lumoda paths, the plan JSONs, the overlap's
    plan moves, the problems."""
    lumoda, runs = o.get("lumoda") or {}, o.get("runs") or {}
    valid, lum_ok, pjs, moves, problems = set(), set(), {}, {}, []
    for i in game.grid_list(scale):
        if i.arm == LUMODA:
            e = lumoda.get(str(i.path)) or {}
            if not e.get("key") or e.get("valid") is False:
                problems.append(f"game.json: the {i.name} Lumoda run is missing ({e.get('skipped', 'no record')}; "
                                "python -m broken_sizes.game grid / measure)")
            elif m := _meta_problem(cache, i.name, e["key"], identity):
                problems.append(m)
            else:
                lum_ok.add(i.path)
            continue
        r = runs.get(i.name)
        lum = (lumoda.get(str(i.path)) or {}).get("key")
        if r is None:
            problems.append(f"game.json: no {i.name} (python -m broken_sizes.game grid / measure)")
        elif r.get("valid") is not True or r.get("measurement") is None:
            reason = r.get("skipped") or ", ".join(a for a, v in (r.get("conservation") or {}).items() if v is not True)
            problems.append(f"game.json: {i.name} invalid ({reason or 'no measurement'})")
        elif r.get("measure_digest") != code:
            problems.append(f"game.json: {i.name} not measured with today's measurement code "
                            "(python -m broken_sizes.game measure)")
        elif lum is None or r.get("lumoda_key") != lum:
            problems.append(f"game.json: {i.name} not measured with its path's Lumoda run "
                            "(python -m broken_sizes.game measure)")
        elif m := _meta_problem(cache, i.name, r.get("key") or "", identity):
            problems.append(m)
        else:
            pj = _find_plan(plans, r, decision[i.arm])
            if m := _plan_problem(pj, r, decision[i.arm], scale):
                problems.append(m)
                continue
            if i.arm in OVERLAP_ARMS and i.path == 0:
                h, m = _read_moves(plans, r, pj)
                if m:
                    problems.append(m)
                    continue
                moves[i.name] = h
            valid.add(i.name)
            pjs[i.name] = pj
    return valid, lum_ok, pjs, moves, problems


def check_forecast(o: dict, code: str, decision_oracle: str) -> tuple[set, list]:
    """The forecast-accuracy records (path × season): valid, with today's measurement and oracle decision code,
    the path's Lumoda and the `opt` run's plan."""
    ok, problems = set(), []
    for p in game.PATHS:
        for z in SEASONS:
            t = ((o.get("forecast") or {}).get(str(p)) or {}).get(z)
            opt = (o.get("runs") or {}).get(game.run_name("opt", z, p)) or {}
            lum = ((o.get("lumoda") or {}).get(str(p)) or {}).get("key")
            expected = {"measure_digest": code, "decision_code": decision_oracle, "lumoda_key": lum,
                        "plan_identity": opt.get("plan_identity")}
            if not t or t.get("valid") is not True or t.get("accuracy") is None:
                problems.append(f"game.json: no forecast accuracy for path {p} {z} (python -m broken_sizes.game measure)")
            elif any(t.get(a) != v for a, v in expected.items()):
                problems.append(f"game.json: the forecast accuracy for path {p} {z} is old (measurement code, oracle "
                                "decision code, Lumoda or the opt plan differ; python -m broken_sizes.game measure)")
            else:
                ok.add((p, z))
    return ok, problems


def prepare(*, small: bool = False, draft: bool = False, output: Path | None = None, demo_path: Path | None = None,
            cache: Path | None = None, plans: Path | None = None, measure_code: str | None = None,
            analysis_code: str | None = None, story_code: str | None = None, decision_codes: dict | None = None,
            identity: dict | None = None) -> ReportData:
    """Reads the inputs and checks their freshness (module note). In the strict mode a missing or old input raises
    `Missing`; in a draft it is written into `ReportData.missing`. `game.json` is needed in both modes. The code
    digests and the identity are given in the tests."""
    scale = "small" if small else "full"
    s_ = game.default_setup(scale)
    output = Path(output) if output is not None else s_.output
    cache = Path(cache) if cache is not None else s_.cache
    plans = Path(plans) if plans is not None else s_.plans
    demo_path = (scenarios.SMALL_TARGET if small else scenarios.TARGET) if demo_path is None else Path(demo_path)
    code = game.measure_code() if measure_code is None else measure_code
    decision = {k: game.decision_code_digest(k) for k in game.ARMS} if decision_codes is None else decision_codes
    identity = run_identity() if identity is None else identity
    o = _json(output / "game.json")
    if o is None:
        raise Missing(f"no {output / 'game.json'}: first python -m broken_sizes.game grid and measure")
    problems = []
    if o.get("scale") != scale:
        problems.append(f"game.json is at scale {o.get('scale')} (expected {scale})")
    valid, lum_ok, pjs, moves, extra = check_runs(o, scale, code, cache, plans, decision, identity)
    problems += extra
    fc, extra = check_forecast(o, code, decision["oracle"])
    problems += extra
    a = _json(output / "analysis.json")
    if a is None:
        problems.append("no analysis.json (python analysis.py)")
    else:
        if a.get("code") != (analysis.code_digest() if analysis_code is None else analysis_code):
            problems.append("analysis.json not written with today's code (python analysis.py)")
        if a.get("data") != identity["data"]:
            problems.append("analysis.json not from today's v4 file (python analysis.py)")
    h = _json(output / "story.json")
    if h is None:
        problems.append("no story.json (python -m broken_sizes.story)")
    else:
        r = (o.get("runs") or {}).get(game.run_name(story.ARM, story.SEASON, story.PATH)) or {}
        lum0 = ((o.get("lumoda") or {}).get(str(story.PATH)) or {}).get("key")
        if h.get("code") != (story.code_digest() if story_code is None else story_code):
            problems.append("story.json not written with today's code (python -m broken_sizes.story)")
        if (h.get("scale"), (h.get("run") or {}).get("key"), h.get("lumoda_key"), h.get("plan_identity"),
                h.get("measure_digest")) != (scale, r.get("key"), lum0, r.get("plan_identity"), code):
            problems.append("story.json not from this game.json's rule AW24 and Lumoda runs (python -m broken_sizes.story)")
    demo = _json(demo_path)
    if demo is None:
        problems.append(f"no {demo_path.name} (python scenarios.py)")
    if small:
        problems.append("SMALL scale: a development output")
    if problems and not (draft or small):
        raise Missing(*problems)
    return ReportData(game=o, analysis=a, story=h, demo_file=demo, scale=scale, draft=draft or small,
                      demo_bytes=demo_path.stat().st_size if demo is not None else None, valid=valid, lumoda=lum_ok,
                      plans=pjs, moves=moves, forecast=fc, missing=problems, measure_code=code)


# ---------------------------------------------------------------------------
# Shortcuts
# ---------------------------------------------------------------------------


def R(v, arm: str, season: str, path: int = 0) -> dict:
    """The valid arm run's record; else `Missing`."""
    name = game.run_name(arm, season, path)
    if name not in v.valid:
        raise Missing(f"run {name}")
    return v.game["runs"][name]


def M(v, arm: str, season: str, path: int = 0) -> dict:
    return R(v, arm, season, path)["measurement"]


def MM(v, arm: str, season: str, path: int = 0) -> list[dict]:
    """The season's or both seasons' (`total`) measurements."""
    return [M(v, arm, z, path) for z in (SEASONS if season == TOTAL else (season,))]


def A(v) -> dict:
    if v.analysis is None:
        raise Missing("analysis.json")
    return v.analysis


def H(v) -> dict:
    if v.story is None:
        raise Missing("story.json")
    return v.story


def F(v, path: int, season: str) -> dict:
    if (path, season) not in v.forecast:
        raise Missing(f"forecast accuracy path {path} {season}")
    return v.game["forecast"][str(path)][season]["accuracy"]


def P(v, arm: str, season: str, path: int = 0) -> dict:
    R(v, arm, season, path)
    return v.plans[game.run_name(arm, season, path)]["info"]


def broken_gap(o: dict, snapshot: str = "before_markdown", scope: str = "all", measure: str = "broken_sizes") -> int:
    return int(o["broken_sizes"][snapshot]["scopes"][scope]["difference"][measure])


def net(oo: list[dict], package: str = constants.DECISION_PACKAGE) -> float:
    return sum(o["money"]["net"][package] for o in oo)


def total(oo: list[dict], f) -> float | None:
    x = [f(o) for o in oo]
    return None if any(_none(a) for a in x) else sum(x)


def ratio(numerator, denominator):
    return None if _none(numerator) or not denominator else numerator / denominator


# ---------------------------------------------------------------------------
# DATA, BROKEN SIZES, SLOW STOCK, ELIGIBILITY (analysis.json)
# ---------------------------------------------------------------------------


def data_section(v, ek) -> None:
    a = A(v)
    print("Source: the published v4 (the data the analyst sees), Collection SKUs (without the One Size size set), "
          "physical stores (Mall + High Street); size ratio 1-2-2-1-1.")
    for z in SEASONS:
        h = a["funnel"][z]
        k, summ = h["discovery"], h["summary"]
        sub(f"{SEASON_LABELS[z]}: the decision morning ({s(h['days_to_markdown'])} days to the markdown)")
        print(f"  {s(k['options'])} options; stocked stores {s(k['stores'])} (physical stores {s(k['physical_stores'])}, "
              f"open with no closure decided {s(k['eligible_stores'])}); stocked (store, option) pairs "
              f"{s(summ['stocked_pairs'])}")
        print(f"  DC: SKUs {s(k['skus'])}, SKUs with DC stock {s(k['skus_in_dc'])}; options with no DC stock at all "
              f"{s(k['options_without_dc'])}")
        print(f"  per option a median of {s(k['stocked_per_option_median'], 0)} stocked, "
              f"{s(k['broken_per_option_median'], 0)} broken pairs; over the last 28 days, pairs selling "
              f"{s(k['last28_threshold'])}+ units {s(k['last28_above'])} "
              f"({percent(ratio(k['last28_above'], summ['stocked_pairs']))})")


def _broken_row(summ: dict) -> list[str]:
    return [s(summ["stocked_pairs"]), s(summ["broken_pairs"]), percent(summ["broken_pair_rate"]),
            s(summ["broken_sizes"]), percent(summ["net_rate"]), s(summ["missing_units"]), percent(summ["gross_rate"]),
            s(summ["narrow_broken_pairs"])]


BROKEN_HEADERS = ["stocked pairs", "broken pairs", "share", "broken sizes", "net", "missing units", "gross",
                  "broken by the narrow definition"]


def broken_sizes_section(v, ek) -> None:
    a = A(v)
    print("Broken size = a size in the ratio with zero stock; net brokenness = broken sizes ÷ sizes; gross = missing "
          "units ÷ ratio units (missing = Σ max(0, ratio − stock)); broken pair = a stocked (store, option) pair with "
          "at least one broken size. Narrow definition (Block transfer): one of the middle sizes (2–4) at zero. "
          "Monday morning snapshots, weeks relative to the markdown week.")
    for z in a["seasons"]:
        b = a["season"][z]
        r = b["reference"]
        sub(f"{SEASON_LABELS[z]}: the reference Monday ({s(b['days_to_markdown'])} days to the markdown, week "
            f"{wk(r['week'])})")
        summ = r["all"]
        print(f"  {s(summ['broken_pairs'])} / {s(summ['stocked_pairs'])} pairs broken ({percent(summ['broken_pair_rate'])}); "
              f"{s(summ['broken_sizes'])} broken sizes, net {percent(summ['net_rate'])}, gross {percent(summ['gross_rate'])} "
              f"({s(summ['missing_units'])} missing units); by the narrow definition {s(summ['narrow_broken_pairs'])} pairs "
              f"(narrow ÷ net {percent(ratio(summ['narrow_broken_pairs'], summ['broken_pairs']))}, gap "
              f"{s(summ['broken_pairs'] - summ['narrow_broken_pairs'])} pairs)")
        for t in constants.PHYSICAL_TYPES:
            x = r["type"][t]
            print(f"  {t}: {s(x['broken_pairs'])} / {s(x['stocked_pairs'])} pairs broken ({percent(x['broken_pair_rate'])}), "
                  f"net {percent(x['net_rate'])}, gross {percent(x['gross_rate'])}")
        print("  by size order (order · ratio · pairs with zero stock · share of the stocked pairs · missing units): "
              + "; ".join(f"{x['size_order']} · {x['ratio']} · {s(x['broken_pairs'])} · {percent(x['share'])} · "
                          f"{s(x['missing_units'])}" for x in r["size_orders"]))
        _table(["week", *BROKEN_HEADERS, "Mall net", "High Street net"],
               [[wk(w["week"]), *_broken_row(w["all"]), percent(w["type"]["Mall"]["net_rate"]),
                 percent(w["type"]["High Street"]["net_rate"])] for w in b["weekly"]])
        top = max(b["weekly"], key=lambda w: (w["all"]["broken_sizes"], -w["week"]))
        print(f"  most broken sizes in week {wk(top['week'])}: {s(top['all']['broken_sizes'])} (net "
              f"{percent(top['all']['net_rate'])})")
    for z, previous in a["previous"].items():
        r, q = a["season"][z]["reference"]["all"], a["season"][previous]["reference"]["all"]
        print(f"  {z} − {previous} on the reference Monday: broken pairs {signed(r['broken_pairs'] - q['broken_pairs'])}, "
              f"net {percent(r['net_rate'])} − {percent(q['net_rate'])} = {point_gap(q['net_rate'], r['net_rate'])}")


def _slow_cell(x: dict) -> str:
    return f"{s(x['n'])} / {s(x['units'])} / {thousand_try(x['cost_value'])}"


def slow_stock_section(v, ek) -> None:
    a = A(v)
    x0 = constants.SLOW_THRESHOLD_OPTION
    print(f"Window {s(constants.SLOW_WINDOW_DAYS)} days, at least {s(constants.SLOW_WINDOW_DAYS)} days on the shelf; "
          f"non-selling = 0 sales in the window, slow = 1 to x (option × store x = {x0}, SKU x = "
          f"{constants.SLOW_THRESHOLD_SKU}). Cell: pairs / store stock (units) / cost value.")
    for z in a["seasons"]:
        b = a["season"][z]
        sub(f"{SEASON_LABELS[z]}")
        _table(["week", "non-selling", *(f"slow x={x}" for x in constants.SLOW_SENSITIVITY), "new",
                "SKU non-selling (units)", "SKU slow (units)", "slow+non-selling in broken pairs",
                "slow+non-selling in full pairs"],
               [[wk(w["week"]), _slow_cell(w["slow"]["pair"][f"x{x0}"]["non_selling"]),
                 *(_slow_cell(w["slow"]["pair"][f"x{x}"]["slow"]) for x in constants.SLOW_SENSITIVITY),
                 s(w["slow"]["pair"][f"x{x0}"]["new"]["n"]), s(w["slow"]["sku"]["non_selling"]["units"]),
                 s(w["slow"]["sku"]["slow"]["units"]), percent(_slow_share(w["slow"]["broken_slow"]["broken"])),
                 percent(_slow_share(w["slow"]["broken_slow"]["full"]))] for w in b["weekly"]])
        r = next(w for w in b["weekly"] if w["week"] == b["reference"]["week"])
        ka = r["slow"]["broken_slow"]
        print(f"  reference Monday (week {wk(r['week'])}): the slow or non-selling share in broken pairs "
              f"{percent(_slow_share(ka['broken']))} ({s(ka['broken']['slow']['n'] + ka['broken']['non_selling']['n'])} "
              f"pairs, {s(ka['broken']['slow']['units'] + ka['broken']['non_selling']['units'])} units), in full pairs "
              f"{percent(_slow_share(ka['full']))}")
        kk = r["slow"]["broken_slow_remaining"]
        print(f"  the same Monday, with the remaining sizes' sales only (a measurement trap, not a comparison: the "
              f"broken pair's sold-out size drops out): in broken pairs {percent(_slow_share(kk['broken']))}, in full "
              f"pairs {percent(_slow_share(kk['full']))}")


def _slow_share(k: dict) -> float | None:
    n = sum(x["n"] for x in k.values()) - k["new"]["n"]
    return ratio(k["slow"]["n"] + k["non_selling"]["n"], n)


def eligibility_section(v, ek) -> None:
    a = A(v)
    print("An eligible receiver candidate (K4, K18): a broken pair whose broken sizes all have zero DC stock at the "
          "decision moment and no open order due before the markdown, the store open with no closure decided.")
    for z in SEASONS:
        h = a["funnel"][z]
        b = h["steps"]
        sub(f"{SEASON_LABELS[z]}: the decision morning")
        _table(["step", "pairs", "share of the previous step", "options"],
               [[FUNNEL_LABELS[x["name"]], s(x["pairs"]), "—" if i == 0 else percent(ratio(x["pairs"], b[i - 1]["pairs"])),
                 s(x["options"])] for i, x in enumerate(b)])
        n = h["reason"]
        print(f"  reasons for leaving out (priority: store, DC, open order): in the DC {s(n['in_dc'])}, open order "
              f"{s(n['open_order'])}, store {s(n['store'])}; eligible {s(n['eligible'])}")
        ek.append((f"ELIGIBILITY {z}: the funnel steps shrink",
                   all(b[i]["pairs"] >= b[i + 1]["pairs"] for i in range(len(b) - 1))))
        ek.append((f"ELIGIBILITY {z}: funnel = the reference snapshot (stocked, broken)",
                   (b[0]["pairs"], b[1]["pairs"]) == (a["season"][z]["reference"]["all"]["stocked_pairs"],
                                                      a["season"][z]["reference"]["all"]["broken_pairs"])))
        ek.append((f"ELIGIBILITY {z}: the last step = the eligible label", b[-1]["pairs"] == n["eligible"]))


# ---------------------------------------------------------------------------
# PLAN
# ---------------------------------------------------------------------------


def _solver(info: dict) -> str:
    return (f"status {info.get('status', '—')}, source {info.get('source', '—')}, gap {percent(info.get('gap'))} (at "
            "most this far from the optimum; — if no gap)")


def plan_section(v, ek) -> None:
    print("Path 0, the decision-morning plans. Route = a distinct (donor, receiver) store pair, across all options.")
    rows = []
    for arm in PATH0_ARMS:
        for z in SEASONS:
            p = M(v, arm, z)["plan"]
            rows.append([arm, z, s(p["moves"]), s(p["units"]), s(p["routes"]), s(p["options"]), s(p["receiver_pairs"]),
                         s(p["receiver_stores"]), s(p["donor_pairs"]), s(p["donor_stores"]), s(p["completed_sets"]),
                         s(p["donors_per_receiver_median"], 1), s(p["units_per_route_median"], 1)])
    _table(["arm", "season", "moves", "units", "routes", "options", "receiver pairs", "receiver stores",
            "donor pairs", "donor stores", "completed sets", "donors per receiver (median)",
            "units per route (median)"], rows)
    for arm in PATH0_ARMS:
        for z in SEASONS:
            p = M(v, arm, z)["plan"]
            print(f"  {arm} {z} where the goods come from: from full sets {s(p['from_full_set_units'])} / {s(p['units'])} "
                  f"units, {percent(p['from_full_set_share'])}; full-set donor pairs {s(p['full_set_donor_pairs'])} / "
                  f"{s(p['donor_pairs'])}; donor cells touched {s(p['donor_cells'])}, down to zero after giving "
                  f"{s(p['emptied_cells'])}; cells in full sets {s(p['full_set_donor_cells'])}, down to zero "
                  f"{s(p['full_set_emptied_cells'])}; single-unit routes {s(p['single_unit_routes'])} / {s(p['routes'])}")
    for arm in PATH0_ARMS:
        for z in SEASONS:
            b, p = P(v, arm, z), M(v, arm, z)["plan"]
            if arm.startswith("rule"):
                t, at = len(b.get("completed_receivers") or []), len(b.get("skipped_receivers") or [])
                print(f"  {arm} {z}: {s(t)} receivers completed, {s(at)} receivers skipped (cannot be completed: left "
                      f"untouched); tried {s(t + at)}")
                ek.append((f"PLAN {arm} {z}: completed receivers = measured receiver pairs", t == p["receiver_pairs"]))
            else:
                print(f"  {arm} {z}: {_solver(b)}")
    parts = []
    for arm in ("opt", "opt_set", "oracle"):
        gg = [P(v, arm, z, p).get("gap") for z in SEASONS for p in game.PATHS]
        none_ = sum(_none(g) for g in gg)
        parts.append(f"{arm} {percent(max(g for g in gg if not _none(g)))}" if not none_
                     else f"{arm} — (no gap: {s(none_)} runs)")
    print("  solver, all paths and both seasons: the largest gap " + ", ".join(parts))
    k, o_ = (total(MM(v, arm, TOTAL), lambda o: o["plan"]["routes"]) for arm in ("rule", "opt"))
    ka, oa = (total(MM(v, arm, TOTAL), lambda o: o["plan"]["units"]) for arm in ("rule", "opt"))
    print(f"  expectation (K13) opt builds fewer but fuller routes: {holds(o_ < k and oa / o_ > ka / k)} (both "
          f"seasons: routes rule {s(k)}, opt {s(o_)}; units per route rule {s(ka / k, 2)}, opt {s(oa / o_, 2)})")


# ---------------------------------------------------------------------------
# PATH 0
# ---------------------------------------------------------------------------


def _snapshot_table(o: dict) -> None:
    rows = []
    for snap, label in SNAPSHOT_LABELS.items():
        k = o["broken_sizes"][snap]["scopes"]
        if k is None:
            rows.append([label, *("—" for _ in SCOPE_LABELS)])
            continue
        rows.append([label, *(f"{signed(k[sc]['difference']['broken_sizes'])} / {signed(k[sc]['difference']['broken_pairs'])}"
                              for sc in SCOPE_LABELS)])
    _table(["snapshot (broken size / broken pair gap)", *SCOPE_LABELS.values()], rows)
    lum = o["broken_sizes"]["before_markdown"]["scopes"]["all"]["lumoda"]
    print(f"  Lumoda on the last Monday before the markdown, all stock: {s(lum['broken_sizes'])} broken sizes, "
          f"{s(lum['broken_pairs'])} broken pairs (net {percent(lum['net_rate'])})")


def _broken_decomposition(o: dict) -> None:
    """The decomposition of the broken-size gap (`metrics.broken_size_decomposition`): a pair whose stock runs out
    leaves the broken count."""
    for snap in DECOMPOSITION_SNAPSHOTS:
        k = o["broken_sizes"][snap]["scopes"]
        for sc in DECOMPOSITION_SCOPES if k is not None else ():
            a = k[sc]["decomposition"]
            print(f"  {SNAPSHOT_LABELS[snap]}, {SCOPE_LABELS[sc]}: gap {signed(k[sc]['difference']['broken_sizes'])} = "
                  f"common {signed(a['common'])}, sold out in the arm {signed(a['sold_out_in_arm'])} "
                  f"({s(a['sold_out_in_arm_pairs'])} pairs), sold out in Lumoda {signed(a['sold_out_in_lumoda'])} "
                  f"({s(a['sold_out_in_lumoda_pairs'])} pairs)")


def _common_total(v, arm: str) -> None:
    oo = MM(v, arm, TOTAL)
    print(f"  {arm} · both seasons common (the broken-size gap in the pairs stocked in both worlds): " + ", ".join(
        f"{SNAPSHOT_LABELS[snap]}, {SCOPE_LABELS[sc]} "
        f"{signed(sum(o['broken_sizes'][snap]['scopes'][sc]['decomposition']['common'] for o in oo))}"
        for snap in DECOMPOSITION_SNAPSHOTS for sc in DECOMPOSITION_SCOPES))


def _path0_summary(v, arm: str, season: str) -> None:
    oo = MM(v, arm, season)
    h = {p: scenarios.raw(oo, p) for p in PACKAGES}
    print(f"  {arm} · {SEASON_LABELS[season]}: net " + ", ".join(f"{PACKAGE_LABELS[p]} {money(h[p]['net_try'])}"
                                                                 for p in PACKAGES)
          + f"; broken-size gap (before the markdown, all stock) {signed(h['medium']['broken_size_gap'])}; "
          f"sell-through field (to the exit) {percent(h['medium']['received_sold'])}, effect "
          f"{percent(h['medium']['incremental_sales'])}")


def path0_section(v, ek) -> None:
    print("The arms against the path's Lumoda run (arm − Lumoda). The same goods: the RPT and price records equal "
          "Lumoda's one for one (conservation).")
    for arm in PATH0_ARMS:
        for z in SEASONS:
            o = M(v, arm, z)
            sub(f"{arm} · {SEASON_LABELS[z]}")
            _snapshot_table(o)
            _broken_decomposition(o)
            sd, mo = o["sell_through"], o["money"]
            print(f"  sell-through: received {s(sd['received_units'])}; to the markdown {s(sd['sold_to_markdown'])}, "
                  f"{percent(sd['field_to_markdown'])}; to the exit {s(sd['sold_to_exit'])}, {percent(sd['field_to_exit'])}; "
                  f"effect {signed(sd['effect_units']['total'])} units, {percent(sd['effect_rate'])} of the units moved")
            print("  revenue gap (season scope): " + ", ".join(
                f"{WINDOW_LABELS[p]} {money(mo['revenue']['season']['difference'][p])}" for p in WINDOW_LABELS))
            print(f"  gross profit gap {money(mo['gross_profit_difference']['season'])}; net " + ", ".join(
                f"{PACKAGE_LABELS[p]} {money(mo['net'][p])}" for p in PACKAGES))
            st = o["stock"]["season"]
            print(f"  stock gap: left at the exit {signed(st['left_at_exit']['difference']['units'])} units, to the "
                  f"outlet {signed(st['to_outlet']['difference']['units'])}, dead stock "
                  f"{signed(st['dead_stock']['difference']['units'])}")
    sub("both seasons (the demo's numbers)")
    for arm in PATH0_ARMS:
        _path0_summary(v, arm, TOTAL)
        _common_total(v, arm)


# ---------------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------------


def paths_section(v, ek) -> None:
    print("5 demand paths (path 0 the published world). Net (medium package) TRY m and the broken-size gap (the last "
          "Monday before the markdown, all stock); ahead = net > 0, shrinks = broken-size gap < 0.")
    for arm in game.MAIN_ARMS:
        for z in (*SEASONS, TOTAL):
            n2 = [rnd(mtry(net(MM(v, arm, z, p))), 2) for p in game.PATHS]
            kb = [sum(broken_gap(o) for o in MM(v, arm, z, p)) for p in game.PATHS]
            md = rnd(statistics.median(n2), 2)
            print(f"  {arm} · {SEASON_LABELS[z]}: net paths 0–4 {', '.join(signed(x, 2) for x in n2)}; "
                  f"ahead on {sum(x > 0 for x in n2)}/5 paths, median {_m2(md)}; broken-size gap "
                  f"{', '.join(signed(x) for x in kb)}; shrinking on {sum(x < 0 for x in kb)}/5 paths, median "
                  f"{signed(statistics.median(kb), 1)}")


# ---------------------------------------------------------------------------
# DECOMPOSITION
# ---------------------------------------------------------------------------


def _decomposition(v, a: str, b: str, z: str, path: int = 0) -> tuple[float, int, float, float]:
    """(the net medium gap in two-decimal TRY m, the broken-size gap a − b, a's and b's net)."""
    na, nb = net(MM(v, a, z, path)), net(MM(v, b, z, path))
    kb = sum(broken_gap(o) for o in MM(v, a, z, path)) - sum(broken_gap(o) for o in MM(v, b, z, path))
    return diff(mtry(nb), mtry(na), 2), kb, na, nb


def plan_overlap(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """The overlap of two plans (`plan.COLUMNS`), per key (`OVERLAP_KEYS`): `common_units` = Σ min(a's units, b's
    units), `share_a`, `share_b` its ratio to the two plans' units (an empty plan None), `distinct_common`,
    `distinct_a`, `distinct_b` the key counts."""
    out = {}
    for name, (key, _) in OVERLAP_KEYS.items():
        x, y = a.groupby(key)["units"].sum(), b.groupby(key)["units"].sum()
        j = pd.concat([x.rename("a"), y.rename("b")], axis=1).fillna(0)
        common = int(j.min(axis=1).sum())
        out[name] = {"common_units": common, "share_a": common / int(x.sum()) if len(x) else None,
                     "share_b": common / int(y.sum()) if len(y) else None,
                     "distinct_common": int(((j["a"] > 0) & (j["b"] > 0)).sum()),
                     "distinct_a": len(x), "distinct_b": len(y)}
    return out


def _moves(v, arm: str, season: str) -> pd.DataFrame:
    R(v, arm, season)
    return v.moves[game.run_name(arm, season, 0)]


def decomposition_section(v, ek) -> None:
    print("The gap between two arms (a − b): net (medium package) the gap of the printed two-decimal levels; the "
          "broken-size gap a's broken-size gap − b's (the last Monday before the markdown, all stock; minus = a shrinks "
          "it more).")
    answer = {}
    for n, a, b, label in DECOMPOSITIONS:
        sub(f"S{n} {a} − {b} ({label})")
        for z in (*SEASONS, TOTAL):
            d2, kb, na, nb = _decomposition(v, a, b, z)
            print(f"  {SEASON_LABELS[z]} {a} − {b}: net (medium) {money_gap(nb, na)}, broken sizes {signed(kb)} "
                  f"({a} {money(na)}, {b} {money(nb)})")
            answer[(n, z)] = (d2, kb)
        if a != "rule" or b != "rule_28":
            paths = [_decomposition(v, a, b, z, p) for z in SEASONS for p in game.PATHS]
            print(f"  all paths and both seasons (10 run pairs): net {a} ahead {sum(x[0] > 0 for x in paths)}/10, "
                  f"median {_m2(rnd(statistics.median(x[0] for x in paths), 2))}; broken sizes {a} shrinks them more "
                  f"{sum(x[1] < 0 for x in paths)}/10")
    for z in SEASONS:
        o_ = plan_overlap(_moves(v, "opt", z), _moves(v, "oracle", z))
        print(f"  plan overlap {SEASON_LABELS[z]} (opt and oracle, path 0, the unit-weighted common share): " + "; ".join(
            f"{label} {percent(o_[k]['share_a'])} of opt's, {percent(o_[k]['share_b'])} of the oracle's"
            for k, (_, label) in OVERLAP_KEYS.items())
            + f"; common routes {s(o_['route']['distinct_common'])} (opt {s(o_['route']['distinct_a'])}, oracle "
            f"{s(o_['route']['distinct_b'])})")
    d3, kb3 = answer[(3, TOTAL)]
    print(f"  expectation (K13) the set condition lowers the gain and shrinks broken sizes more: {holds(d3 > 0 and kb3 > 0)} "
          f"(opt − opt_set both seasons: net {_m2(d3)}, broken sizes {signed(kb3)})")
    question(3, f"where optimisation stands against the rule, is completing sets the right goal: opt − opt_set over "
                f"both seasons net (medium) {_m2(d3)}, broken sizes {signed(kb3)} (opt_set shrinks broken sizes "
                f"{direction(kb3, 'more', 'less', 'the same')}, the set condition "
                f"{direction(d3, 'lowers', 'raises', 'does not change')} the gain)")
    d4, kb4 = answer[(4, TOTAL)]
    question(4, f"STD or the last 28 days: rule − rule_28 over both seasons net (medium) {_m2(d4)}, broken sizes "
                f"{signed(kb4)} ({direction(d4, 'the score with STD ahead', 'the last 28 days ahead', 'the two the same')})")
    d7, kb7 = answer[(7, TOTAL)]
    question(7, f"the share of the forecast error: oracle − opt over both seasons net (medium) {_m2(d7)}, broken sizes "
                f"{signed(kb7)} (the value of knowing the demand and the price path)")


# ---------------------------------------------------------------------------
# SELL-THROUGH
# ---------------------------------------------------------------------------


def _st_total(oo: list[dict]) -> dict:
    sd = [o["sell_through"] for o in oo]
    out = {a: total(sd, lambda x, a=a: x[a]) for a in ("received_units", "sold_to_markdown", "sold_to_exit",
                                                       "donor_loss_units", "receiver_gain_units")}
    out["effect_units"] = {p: total(sd, lambda x, p=p: x["effect_units"][p]) for p in WINDOW_LABELS}
    out["effect_units_physical"] = {p: total(sd, lambda x, p=p: x["effect_units_physical"][p]) for p in WINDOW_LABELS}
    out["moved"] = sum(o["plan"]["units"] for o in oo)
    out["field_to_markdown"] = ratio(out["sold_to_markdown"], out["received_units"])
    out["field_to_exit"] = ratio(out["sold_to_exit"], out["received_units"])
    out["effect_rate"] = ratio(out["effect_units"]["total"], out["moved"])
    return out


def sell_through_section(v, ek) -> None:
    print("The field measure: the receiver cell's sales after arrival (capped at the units received) ÷ received. The "
          "true effect (in simulation only): the net sales gap of the transferred options across every store and "
          "channel ÷ units moved.")
    for arm in PATH0_ARMS:
        for z in (*SEASONS, TOTAL):
            t = _st_total(MM(v, arm, z))
            e, f = t["effect_units"], t["effect_units_physical"]
            print(f"  {arm} · {SEASON_LABELS[z]}: received {s(t['received_units'])}; field to the markdown "
                  f"{percent(t['field_to_markdown'])}, to the exit {percent(t['field_to_exit'])}; effect " + ", ".join(
                      f"{p} {signed(e[p])}" for p in WINDOW_LABELS) + f" units, {percent(t['effect_rate'])} of the units "
                  f"moved; in the physical stores {signed(f['total'])}; at the donor {signed(t['donor_loss_units'])}, "
                  f"at the receiver {signed(t['receiver_gain_units'])} units")
    o = {z: M(v, "rule", z) for z in SEASONS}
    kb = {z: (broken_gap(o[z], scope="transferred"), broken_gap(o[z])) for z in SEASONS}
    sd = {z: o[z]["sell_through"] for z in SEASONS}
    question(1, "the rule's broken sizes on the last Monday before the markdown " + "; ".join(
        f"{z} in the transferred pairs {signed(kb[z][0])}, in all stock {signed(kb[z][1])}" for z in SEASONS)
        + "; the sell-through of the goods received (field) " + "; ".join(
        f"{z} to the markdown {percent(sd[z]['field_to_markdown'])}, to the exit {percent(sd[z]['field_to_exit'])}"
        for z in SEASONS))
    t = _st_total(MM(v, "rule", TOTAL))
    e = t["effect_units"]
    share = {p: ratio(e[p], e["total"]) for p in ("full_price", "markdown", "outlet")}
    rg = {p: total(MM(v, "rule", TOTAL), lambda x, p=p: x["money"]["revenue"]["season"]["difference"][p])
          for p in WINDOW_LABELS}
    # a share means something only if the three windows have the same sign: the share of a mixed-sign total exceeds 100%
    windows = [e[p] for p in ("full_price", "markdown", "outlet")]
    same = min(windows) >= 0 or max(windows) <= 0
    question(5, "the sales saved (rule, both seasons, every channel): " + ", ".join(
        f"{p} {signed(e[p])} units" + (f", share {percent(share[p])}" if same else "")
        for p in ("full_price", "markdown", "outlet"))
        + f" = {signed(e['total'])} units; revenue gap full price {money(rg['full_price'])}, markdown "
        f"{money(rg['markdown'])}, outlet {money(rg['outlet'])}")
    question(6, f"what the field does not see (rule, both seasons): the field sees {s(t['sold_to_exit'])} units sold at "
                f"the receiver to the exit, the true effect is {signed(e['total'])} units; the sales lost at the donor "
                f"{signed(t['donor_loss_units'])} units, the gain at the receiver {signed(t['receiver_gain_units'])} units")


# ---------------------------------------------------------------------------
# MONEY
# ---------------------------------------------------------------------------


def money_section(v, ek) -> None:
    print("Revenue gap sales.revenue (net TRY, returns included), every store and channel, decision → exit + 84; the "
          "supply is the same in the arms, so it is the contribution gap. Cost = picking × units + carriage × routes + "
          "wear × cost value; net = revenue gap − cost. Packages (TRY per unit, TRY per route, wear rate 0–1): "
          + "; ".join(f"{PACKAGE_LABELS[p]} {s(k.picking_unit_try, 1)} / {s(k.carriage_route_try, 1)} / "
                      f"{s(k.wear_rate, 2)}" for p, k in constants.COST_PACKAGES.items()))
    for arm in PATH0_ARMS:
        for z in (*SEASONS, TOTAL):
            oo = MM(v, arm, z)
            rg = total(oo, lambda o: o["money"]["revenue"]["season"]["difference"]["total"])
            rt = total(oo, lambda o: o["money"]["revenue"]["transferred"]["difference"]["total"])
            gp = total(oo, lambda o: o["money"]["gross_profit_difference"]["season"])
            cost = {p: total(oo, lambda o, p=p: o["money"]["cost"][p]["total"]) for p in PACKAGES}
            print(f"  {arm} · {SEASON_LABELS[z]}: revenue gap {money(rg)} (in the transferred options {money(rt)}), "
                  f"gross profit gap {money(gp)}; cost " + ", ".join(f"{PACKAGE_LABELS[p]} {money(cost[p])}"
                                                                    for p in PACKAGES)
                  + "; net " + ", ".join(f"{PACKAGE_LABELS[p]} {money(net(oo, p))}" for p in PACKAGES))
            if z == "AW24":
                m = oo[0]["money"]["cost"]["medium"]
                print(f"    the medium package's cost parts: picking {money(m['picking'])}, carriage "
                      f"{money(m['carriage'])}, wear {money(m['wear'])}")
    sub("net with the off-test revenue (medium package; the off-test revenue does not enter the net, SIDE EFFECTS)")
    for arm in PATH0_ARMS:
        for z in (*SEASONS, TOTAL):
            oo = MM(v, arm, z)
            n, d = net(oo, "medium"), total(oo, lambda o: o["side_effects"]["off_test_revenue_difference"])
            print(f"  {arm} · {SEASON_LABELS[z]}: net {money(n)}, off-test revenue {money(d)}, total {money(n + d)}")
    hi = rnd(mtry(net(MM(v, "rule", TOTAL), "high")), 2)
    print(f"  expectation (K13) the rule, which ignores cost, turns negative in the high package: {holds(hi < 0)} (rule "
          f"both seasons high package net {_m2(hi)})")
    question(2, "is the transfer worth its cost (both seasons, net = revenue gap − cost): " + "; ".join(
        f"{arm} " + ", ".join(f"{PACKAGE_LABELS[p]} {_m2(rnd(mtry(net(MM(v, arm, TOTAL), p)), 2))}" for p in PACKAGES)
        + f" ({_worth_words([rnd(mtry(net(MM(v, arm, TOTAL), p)), 2) for p in PACKAGES])})"
        for arm in ("rule", "opt_set", "opt")))


def _worth_words(nn: list[float]) -> str:
    n = sum(x > 0 for x in nn)
    return ("worth it in all three packages" if n == 3 else "worth it in no package" if n == 0
            else f"worth it in {n} packages")


# ---------------------------------------------------------------------------
# FORECAST
# ---------------------------------------------------------------------------


def forecast_section(v, ek) -> None:
    print("The forecast the arms see (forecast.horizon_demand) against the oracle's true demand (referee.oracle_input), "
          "the same cells: Σ expected demand, WAPE = Σ |forecast − oracle| ÷ Σ oracle, bias = Σ forecast ÷ Σ oracle − 1. "
          "All cells and the opt plan's receiver cells.")
    for z in SEASONS:
        t = F(v, 0, z)
        sub(f"path 0 · {SEASON_LABELS[z]}")
        for scope, label in (("all", "all cells"), ("receiver", "opt's receiver cells")):
            x = t[scope]
            print(f"  {label} ({s(x['cells'])} cells): " + "; ".join(
                f"{e} forecast {s(x[e]['forecast'], 0)}, oracle {s(x[e]['oracle'], 0)}, WAPE {percent(x[e]['wape'])}, "
                f"bias {percent(x[e]['bias'])}" for e in ("mu_full", "mu_markdown", "total")))
        ek.append((f"FORECAST {z}: the receiver cells are a subset of all cells", t["receiver"]["cells"] <= t["all"]["cells"]))
    sub("all paths (total demand, all cells)")
    for z in SEASONS:
        print(f"  {SEASON_LABELS[z]}: " + "; ".join(
            f"path {p} WAPE {percent(F(v, p, z)['all']['total']['wape'])}, bias "
            f"{percent(F(v, p, z)['all']['total']['bias'])}" for p in game.PATHS))


# ---------------------------------------------------------------------------
# SIDE EFFECTS
# ---------------------------------------------------------------------------


def side_effects_section(v, ek) -> None:
    print("Arm − Lumoda, decision → exit + 84. Replenishment and Lumoda's manual transfer are reactive (they do not "
          "change the total of the goods); continuous supply reacts to the chain's sales in Basic/NOS (Ruling R25).")
    for arm in PATH0_ARMS:
        for z in SEASONS:
            e = M(v, arm, z)["side_effects"]
            print(f"  {arm} · {z}: replenishment {signed(e['replenishment_units_difference']['season'])} units (all SKUs "
                  f"{signed(e['replenishment_units_difference']['all'])}), manual transfer "
                  f"{signed(e['manual_transfer_units_difference']['season'])} (all "
                  f"{signed(e['manual_transfer_units_difference']['all'])}), unmet demand "
                  f"{signed(e['unmet_demand_difference'])} (Lumoda {s(e['unmet_demand_lumoda'])}), off-test revenue "
                  f"{money(e['off_test_revenue_difference'])}, continuous orders "
                  f"{signed(e['continuous_order_units_difference'])} units")


# ---------------------------------------------------------------------------
# STORY
# ---------------------------------------------------------------------------


def _donor_sales(size: str, l: dict) -> str:
    if not l["units"]:
        return f"{size} does not sell"
    return (f"{size} sells {s(l['units'])} units, the first sale {s(l['first_day'])} days after the decision, "
            f"{s(l['first_price'], 2)} TRY")


def story_section(v, ek) -> None:
    h = H(v)
    sc = h["scene"]
    print(f"Path 0, {h['season']}, the {h['arm']} arm, {s(h['receiver_pairs'])} receiver pairs. Level {h['level']} (the "
          "order the filter loosens: full, two_donors, out_of_city); candidates per level " + ", ".join(
              f"{a} {s(n)}" for a, n in h["levels"].items()))
    o, rc = sc["option"], sc["receiver"]
    print(f"  option: {o['model_name']} ({o['colour']}, {o['subcategory']}), list price {s(o['list_price'], 2)} TRY")
    print(f"  receiver: {rc['name']} ({rc['city']}); sizes on the decision morning " + ", ".join(
        f"{b} {s(a)}" for b, a in sc["decision"]["sizes"].items()) + " (size ratio " + ", ".join(
        f"{b} {s(a)}" for b, a in sc["decision"]["size_ratio"].items()) + "); broken sizes "
        + ", ".join(sc["decision"]["broken_sizes"]) + " (DC stock " + ", ".join(
        f"{b} {s(a)}" for b, a in sc["decision"]["broken_dc"].items()) + ")")
    for x in sc["donors"]:
        print(f"  donor {x['name']} ({x['city']}): {s(x['units'])} units (" + ", ".join(
            f"{b} {s(a)}" for b, a in x["sizes"].items()) + f"), arrival {s(x['arrival_day'])} days after the decision, "
            "in Lumoda without the transfer " + "; ".join(_donor_sales(b, l) for b, l in x["lumoda"].items()))
    outside = sum(x["city"] != story.ISTANBUL for x in sc["donors"])
    print(f"  donors {s(len(sc['donors']))} (outside Istanbul {s(outside)}); received {s(sc['received'])} units (" + ", ".join(
        f"{b} {s(a)}" for b, a in sc["received_sizes"].items()) + f"); the earliest arrival "
        f"{s(sc['earliest_arrival_day'])} days after the decision, the latest arrival {s(sc['latest_arrival_day'])} days "
        f"after the decision; {s(sc['days_to_markdown'])} days to the markdown")
    bu, ca = sc["budget"], sc["carriage"]
    a_, d_ = rnd(bu["receiver"]["try"], 0), rnd(bu["donors"]["try"], 0)
    print(f"  scene budget (arm − Lumoda, the same cells, decision to exit): receiver {signed(bu['receiver']['units'])} "
          f"units, {signed(a_)} TRY; donors {signed(bu['donors']['units'])} units, {signed(d_)} TRY; net "
          f"{signed(bu['net']['units'])} units, {signed(a_ + d_)} TRY")
    print(f"  carriage: {s(ca['routes'])} routes, low cost {s(ca['low'])} TRY, medium cost {s(ca['medium'])} TRY")
    sm = sc["sales_to_markdown"]
    print(f"  the receiver's sales up to the markdown day (positive units): in the rule arm in the sizes received "
          f"{s(sm['rule']['received_sku'])}, in the option {s(sm['rule']['option'])}; in Lumoda in the same cells "
          f"{s(sm['lumoda']['received_sku'])} and {s(sm['lumoda']['option'])}; by the field measure "
          f"{s(sc['field_to_markdown'])} / {s(sc['received'])}")
    bm = sc["before_markdown"]
    for arm, label in (("rule", "in the rule arm"), ("lumoda", "in Lumoda")):
        x = bm[arm]
        print(f"  the last Monday before the markdown {label}: " + ", ".join(f"{b} {s(a)}" for b, a in x["sizes"].items())
              + f" ({'broken: ' + ', '.join(x['broken_sizes']) if x['broken'] else 'full set'})")
    a0 = h["candidates"][0]
    ek.append(("STORY: the scene is the first candidate", (a0["receiver"], a0["option_id"], a0["received"])
               == (rc["store_id"], o["option_id"], sc["received"])))
    ek.append(("STORY: donor units = received = size units",
               sum(x["units"] for x in sc["donors"]) == sc["received"] == sum(sc["received_sizes"].values())))
    ek.append(("STORY: the broken sizes' DC stock is zero", all(a == 0 for a in sc["decision"]["broken_dc"].values())))
    ek.append(("STORY: the pair enters the markdown broken in Lumoda", bm["lumoda"]["broken"] is True))
    gg = [x["arrival_day"] for x in sc["donors"]]
    ek.append(("STORY: the earliest and latest arrival = the donors' arrivals",
               (min(gg), max(gg)) == (sc["earliest_arrival_day"], sc["latest_arrival_day"])))
    ek.append(("STORY: scene budget net = receiver + donors",
               bu["net"]["units"] == bu["receiver"]["units"] + bu["donors"]["units"]
               and _same(bu["net"]["try"], bu["receiver"]["try"] + bu["donors"]["try"], 1e-6)))
    ek.append(("STORY: carriage = donor routes × per route",
               ca["routes"] == len(sc["donors"])
               and all(_same(ca[p], ca["routes"] * constants.COST_PACKAGES[p].carriage_route_try)
                       for p in ("low", "medium"))))
    question(8, f"the story scene: {rc['name']} ({rc['city']}), {o['model_name']}: the broken sizes "
                f"{', '.join(sc['decision']['broken_sizes'])} (not in the DC) are completed by {s(len(sc['donors']))} "
                f"donors with {s(sc['received'])} units; up to the markdown "
                f"{s(sm['rule']['received_sku'])} sales from the sizes received in the rule arm, in Lumoda in the same "
                f"cells {s(sm['lumoda']['received_sku'])}; in Lumoda the pair enters the markdown "
                f"{'broken' if bm['lumoda']['broken'] else 'full'}")


# ---------------------------------------------------------------------------
# DEMO, CONSERVATION
# ---------------------------------------------------------------------------


def demo_section(v, ek) -> None:
    res = scenarios.results(v.game)
    print(f"  {len(res)} combinations: arm {{{', '.join(scenarios.ARMS)}}} × cost_package "
          f"{{{', '.join(scenarios.PACKAGES)}}} × season {{{', '.join(scenarios.SEASONS)}}}; cards net (TRY m), "
          "broken-size gap, field and effect sell-through (percent; money and percentages the two-decimal value "
          "rounded once)")
    labels = {p["name"]: p["value_labels"] for p in scenarios.PARAMETERS}
    rows = []
    for a, r in res.items():
        arm, package, sz = a.split("|")
        z = scenarios.SEASONS[sz] or TOTAL
        oo, summ = MM(v, arm, z), r["summary"]
        rows.append([f"{labels['arm'][arm]} · {labels['cost_package'][package]} · {labels['season'][sz]}",
                     signed(summ["net_gap_mtry"], 1), signed(summ["broken_size_gap"]),
                     pct(summ["received_sold_pct"], 1), pct(summ["incremental_sales_pct"], 1)])
        t = _st_total(oo)
        ek.append((f"DEMO {a}: cards = report", (
            summ["net_gap_mtry"], summ["broken_size_gap"], summ["received_sold_pct"], summ["incremental_sales_pct"]) == (
            one_decimal(rnd(mtry(net(oo, package)), 2)), sum(broken_gap(o) for o in oo),
            one_decimal(rnd(100 * t["field_to_exit"], 2)), one_decimal(rnd(100 * t["effect_rate"], 2)))))
    _table(["combination", "net (TRY m)", "broken-size gap", "field sell-through", "effect sell-through"], rows)
    ek.append(("DEMO: 27 combinations",
               len(res) == len(scenarios.ARMS) * len(scenarios.PACKAGES) * len(scenarios.SEASONS)))
    file = v.demo_file
    if file is None or file != scenarios.build(v.game):
        if not v.draft:
            raise AssertionError("DEMO: the site file is not the same as scenarios.build()")
        print("  [missing: the demo file is not current]")
    else:
        print(f"  site file {scenarios.TARGET.name}: version {file['version']} (a digest of the content)")
    if v.demo_bytes is not None or not v.draft:
        ek.append(("DEMO: the site file within the budget", v.demo_bytes is not None and v.demo_bytes < scenarios.BUDGET))


def _same(a, b, tol: float = 1e-9) -> bool:
    return (_none(a) and _none(b)) or (not _none(a) and not _none(b) and abs(float(a) - float(b)) <= tol)


def conservation_section(v, ek) -> None:
    for i in game.grid_list(v.scale):
        if i.arm == LUMODA or i.name not in v.valid:
            continue
        r = v.game["runs"][i.name]
        ek.append((f"{i.name}: conservation ({', '.join(CONSERVATION_CONDITIONS)})",
                   all((r.get("conservation") or {}).get(a) is True for a in CONSERVATION_CONDITIONS)))
        ek.append((f"{i.name}: the measurement's season", r["measurement"].get("season") == i.season))
        ek.append((f"{i.name}: the plan's input is the path's Lumoda", (v.plans[i.name]["info"] or {}).get("input")
                   == {"path": i.path, "lumoda_key": r["lumoda_key"]}))
        o = r["measurement"]
        ek.append((f"{i.name}: broken-size decomposition common + sold out in the arm + sold out in Lumoda = gap",
                   all(k["decomposition"]["common"] + k["decomposition"]["sold_out_in_arm"]
                       + k["decomposition"]["sold_out_in_lumoda"] == k["difference"]["broken_sizes"]
                       for snap in o["broken_sizes"].values() for k in (snap["scopes"] or {}).values())))
        pl = o["plan"]
        ek.append((f"{i.name}: where the goods come from agrees with the plan summary (full set ≤ total, emptied ≤ "
                   "touched, single-unit routes ≤ routes)",
                   pl["from_full_set_units"] <= pl["units"]
                   and _same(pl["from_full_set_share"], ratio(pl["from_full_set_units"], pl["units"]))
                   and pl["full_set_donor_pairs"] <= pl["donor_pairs"]
                   and pl["full_set_emptied_cells"] <= pl["emptied_cells"] <= pl["donor_cells"]
                   and pl["full_set_emptied_cells"] <= pl["full_set_donor_cells"] <= pl["donor_cells"]
                   and pl["single_unit_routes"] <= pl["routes"]))
        sd, t, h = o["sell_through"], _st_total([o]), scenarios.raw([o], constants.DECISION_PACKAGE)
        ek.append((f"{i.name}: the sell-through rates derived again = those metrics measured (report and demo)",
                   all(_same(a, b) for a, b in ((t["field_to_markdown"], sd["field_to_markdown"]),
                                                (t["field_to_exit"], sd["field_to_exit"]),
                                                (t["effect_rate"], sd["effect_rate"]),
                                                (h["received_sold"], sd["field_to_exit"]),
                                                (h["incremental_sales"], sd["effect_rate"])))))
    ek.append(("every grid run valid and measured",
               v.draft or len(v.valid) + len(v.lumoda) == len(game.grid_list(v.scale))))
    if v.analysis is not None and v.scale == "full":
        ek.append(("DATA from the published DuckDB", v.analysis.get("source") == "published"))
        for z in SEASONS:                 # path 0 Lumoda = the published v4: the decision morning's brokenness the same in both
            if game.run_name("rule", z, 0) in v.valid:
                lum = M(v, "rule", z)["broken_sizes"]["decision"]["scopes"]["all"]["lumoda"]
                hu = v.analysis["funnel"][z]["summary"]
                ek.append((f"ELIGIBILITY {z}: analysis.json decision morning = the decision snapshot of path 0's Lumoda run",
                           all(hu[a] == lum[a] for a in ("stocked_pairs", "broken_pairs", "narrow_broken_pairs",
                                                         "broken_sizes", "missing_units"))))
    n = conservation(ek)
    print(f"  {s(n)} checks held: the conservation of {s(len(v.valid))} runs ({', '.join(CONSERVATION_CONDITIONS)}), the "
          "measurement's season, the plan's input, the broken-size decomposition, where the goods come from, the "
          "sell-through rates derived again; the plan cache with today's decision code; the eligibility funnel; the "
          "story scene; the demo cards.")
    print(f"  game.json records with today's measurement code ({v.measure_code[:12]}); analysis.json "
          f"{(v.analysis or {}).get('code', '—')[:12]}; story.json {(v.story or {}).get('code', '—')[:12]}.")


SECTIONS = [
    ("DATA", data_section), ("BROKEN SIZES", broken_sizes_section), ("SLOW STOCK", slow_stock_section),
    ("ELIGIBILITY", eligibility_section), ("PLAN", plan_section), ("PATH 0", path0_section), ("PATHS", paths_section),
    ("DECOMPOSITION", decomposition_section), ("SELL-THROUGH", sell_through_section), ("MONEY", money_section),
    ("FORECAST", forecast_section), ("SIDE EFFECTS", side_effects_section), ("STORY", story_section),
    ("DEMO", demo_section), ("CONSERVATION", conservation_section),
]


def body(v) -> None:
    """Every section in order; conservation last (AssertionError if it fails). In a draft a section raising
    `Missing` is skipped."""
    print("Broken-size transfer and Broken sizes and slow-moving stock — the v4 report. Source: output/game.json "
          f"(python -m broken_sizes.game), output/analysis.json, output/story.json, the plan cache, "
          f"site/src/data/scenarios/{scenarios.TARGET.name}.")
    ek: list = []
    skipped = []
    for name, f in SECTIONS:
        heading(name)
        try:
            f(v, ek)
        except Missing as e:
            if not v.draft:
                raise
            print(f"  [missing: {'; '.join(e.items)}]")
            skipped.append(name)
    if v.draft:
        print(f"\nDRAFT: {s(len(v.missing))} missing or old inputs, {s(len(skipped))} sections skipped (this output "
              "cannot be a source for the articles):")
        for e in v.missing:
            print(f"  {e}")
        if "CONSERVATION" in skipped:
            return
    conservation(ek)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="report.py", description=__doc__.split("\n")[0])
    p.add_argument("--draft", action="store_true", help="a format check with old or missing inputs (exit 2)")
    p.add_argument("--small", action="store_true", help="the SMALL scale's outputs (output/small/; exit 2)")
    a = p.parse_args(argv)
    try:
        v = prepare(small=a.small, draft=a.draft)
    except Missing as e:
        print("Missing:\n  " + "\n  ".join(e.items), file=sys.stderr)
        return 1
    code, text = buffered(lambda: body(v))
    if code:
        return code
    if years(text):
        print(f"conservation broken: the report prints a year ({', '.join(sorted(set(years(text))))})", file=sys.stderr)
        return 1
    sys.stdout.write(text)
    return 2 if v.draft else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
