"""EVERY published number of the Markdown calendar series (6 articles, `/markdown/markdown-calendar/`) is
printed from here (v4).

    cd cases\\markdown-calendar
    set PYTHONIOENCODING=utf-8
    ..\\..\\.venv\\Scripts\\python -m markdown_calendar.game calibration      # output/calibration.json
    ..\\..\\.venv\\Scripts\\python -m markdown_calendar.game grid             # output/game.json (runs, measurement)
    ..\\..\\.venv\\Scripts\\python -m markdown_calendar.game grid --block ablation   # the rule's decomposition (R24)
    ..\\..\\.venv\\Scripts\\python analysis.py                                # output/analysis.json (no runs)
    ..\\..\\.venv\\Scripts\\python -m markdown_calendar.story                 # output/story.json
    ..\\..\\.venv\\Scripts\\python scenarios.py                               # demo JSON
    ..\\..\\.venv\\Scripts\\python report.py > output\\report.txt
    ..\\..\\.venv\\Scripts\\python report.py --draft                          # a format check with missing inputs
    ..\\..\\.venv\\Scripts\\python report.py --small                          # output/small/ (development)

Standing rule: a new number goes in here before it enters an article; the shared number check
(`..\\..\\.venv\\Scripts\\python -m retail_analytics.number_check --articles
..\\..\\site\\src\\content\\article\\markdown\\markdown-calendar --report output\\report.txt`) checks that every number
of the articles appears in this output. Numbers are printed in English (comma thousands, point decimals,
`12.34%`, `−0.32`). Made-up numbers are forbidden; the narrative values put in by hand are only in
NARRATIVE ASSUMPTIONS. The report prints no calendar date and no year (in the lines that go into the articles
no year apart from season codes; days are printed as weeks relative to the markdown week or to the launch).

Sections (`SECTIONS`, in this order; spec §5). Each headline question (spec §4.6) is a single `QUESTION n · …`
line in its section (the answer from the printed values; the direction words from the computed value):

    DATA                  the end-of-season funnel, Lumoda's step distribution, its markdown-start STR and
                          quartiles, weekly sales, late RPT; the ranges over five seasons
    ELASTICITY            the learnt ε̂ (plain, markdown, promotion) and the true ε; the one-option
                          calculation (QUESTION 4)
    CALIBRATION           the rule's α and the uniform rate grid (two calibration seasons), against Lumoda
    PATH 0                every arm, every metric, two seasons and the total; the gaps to Lumoda (QUESTIONS 1,
                          3, 6)
    DECOMPOSITION         to whom / when / interaction / how deep (QUESTION 5); the source of the coverage rule:
                          Lumoda → rule_calendar → rule, rule_no_dc → rule (Ruling R24; QUESTION 2)
    QUARTILES             the gain by Lumoda's markdown-start STR quartiles (QUESTION 7)
    PATHS                 5 demand paths: the contribution gap to Lumoda, min / median / max, k/n ahead
    FORECAST ACCURACY     the forecast sales of the arms' Monday log ↔ realised (WAPE)
    SIDE EFFECTS          the non-test options' revenue gap, substitution, manual transfer
    STORY                 the two jumpsuits (weekly series, stock, arms), the Lumberjack Shirt, the Monday list
                          (QUESTION 8)
    DEMO                  18 combinations, the site file
    NARRATIVE ASSUMPTIONS
    CONSERVATION          the runs' contracts, the same goods, path 0's learning from the published data, the
                          decision-moment check, freshness

The report is written to a buffer first; if conservation fails or an input is missing or old (a grid run is
missing, or not measured with today's measure code or with its path's current Lumoda run, the run's cache
folder is missing or its `meta.json` was not run with today's case and Initial allocation code digest, the v4
data fingerprint, the library versions, in the R24 arms with `policy_ablation.CODE`; `analysis.json` is not from
this game.json's path 0 Lumoda; `analysis.json`, `story.json` not written with today's code; `calibration.json`
not with today's measure code; the demo file not equal to `scenarios.build()`) not a single line goes to stdout,
the message goes to stderr, exit code 1 (`Missing`). `--draft` passes the sections relying on a missing input as
"[missing: …]" and lists them at the end (exit code 2; this output cannot be a source for the articles);
`--small` reads the SMALL scale's outputs (always a draft). Every gap and ratio printed is computed from the
printed operands (`rnd`, `diff`, `ratio`); every one-decimal gap is the two-decimal gap rounded once (`diff1`):
one value for one quantity. Measured times are not printed. This file reads no data (apart from the v4 file's
fingerprint) and runs no simulation.

Money is in million TRY (two decimals; beside a gap, in brackets, a one-decimal value rounded once),
percentages two decimals, units whole. The definitions are in the notes of `markdown_calendar/metrics.py`
(PATH 0 on) and `analysis.py` (DATA).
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

from initial_allocation import engine
from markdown_calendar import constants, game, ordering, policy_ablation, simulation, story

import analysis
import scenarios

ROOT = Path(__file__).resolve().parent
SEASONS = ("SS25", "AW24")             # the articles' main scene first
TOTAL = "total"
SEASON_LABELS = {"SS25": "SS25 (summer)", "AW24": "AW24 (winter)", TOTAL: "both seasons"}
LUMODA = game.LUMODA
CONSERVATION_FIELDS = ("rpt_identical", "initial_allocation_identical", "supply_identical", "ladder",
                       "no_shallowing", "window", "calendar_floor")

NARRATIVE_ASSUMPTIONS = {
    "cast": "the Istanbul stores are Ali's, the Anatolian (outside Istanbul) stores Veli's (allocators); Pelin is "
            "the planner and owns the markdown list (Lumoda's rule is Pelin's table); Pars is the analyst who "
            "opens the data",
    "istanbul": "Istanbul = the store's city \"Istanbul\" (physical stores, outlet and online excluded); Anatolia = "
                "the other physical stores",
    "in_may": "\"opt marks the jumpsuit down in May\" = opt's first week with a rate is before the day Lumoda's "
              "rule could start (markdown − 28) (STORY `lesson`); the calendar name does not go into the article",
    "decision_day": "\"decision day\" = the first Monday of the option's free decision window, max(markdown − 56, "
                    "launch + 42) (Ruling R9); \"markdown day\" = the Monday of the markdown week",
    "week": "weeks start on Monday; \"week k\" relative to the markdown week (0 the markdown week, −8 8 weeks "
            "before the markdown); \"launch week k\" k weeks after the launch",
    "markdown_try": "markdown TRY and the outlet discount are the metrics definition in every section (positive "
                    "sales, no promotion, the mainline and online lane, rate > 0, launch → exit; before returns; "
                    "the outlet lane exit → + 84); DATA's \"exploration definitions\" (spec §0's markdown-period "
                    "values net of returns) are only in analysis.json, not printed in the report (Ruling R21)",
    "small": "at the SMALL scale the scene's options do not exist; the story prints fallback options chosen by "
             "rule (development only)",
}

# metric → (label, kind): t money (million TRY), y percentage, a units, h weeks (one decimal)
METRICS = (
    ("contribution", "season contribution", "t"), ("total_revenue", "total revenue", "t"),
    ("season_revenue", "season revenue", "t"), ("outlet_revenue", "outlet revenue", "t"),
    ("gross_profit", "gross profit", "t"), ("markdown_try", "markdown TRY", "t"),
    ("markdown_try_online", "  online markdown TRY", "t"), ("promotion_try", "promotion TRY", "t"),
    ("transaction_discount_try", "transaction discount TRY", "t"), ("outlet_discount_try", "outlet discount TRY", "t"),
    ("full_price_str", "full-price STR", "y"), ("end_str", "end STR", "y"), ("supply_units", "supply (units)", "a"),
    ("exit_left_units", "left at exit", "a"), ("exit_left_store_units", "  in stores", "a"),
    ("exit_left_dc_units", "  in the DC", "a"), ("exit_left_list_value", "left at exit, list value", "t"),
    ("exit_left_cost", "left at exit, cost value", "t"), ("dead_stock_units", "dead stock", "a"),
    ("dead_stock_cost", "dead stock, cost value", "t"), ("marked_down_options", "marked-down options", "a"),
    ("first_markdown_week_median", "first markdown week (median)", "h"),
    ("mean_deepest", "mean deepest rate", "y"),
    ("exempt_markdown_start_str", "the exempt options' markdown-start STR", "y"),
    ("availability", "availability", "y"), ("lost_sales_rate", "lost sales rate", "y"))
GAP_METRICS = ("contribution", "total_revenue", "gross_profit", "markdown_try", "outlet_discount_try",
               "full_price_str", "end_str", "exit_left_units", "dead_stock_units", "dead_stock_cost",
               "marked_down_options", "availability")
DECIMALS = {"t": 2, "y": 2, "a": 0, "h": 1}
ARM_LABELS = {LUMODA: "Lumoda", "uniform": "uniform", "rule": "rule", "opt_trap": "opt_trap", "opt": "opt",
              "opt_calendar": "opt_calendar", "opt_no_early": "opt_no_early", "opt_floor": "opt_floor",
              "oracle": "oracle"}
PATH0 = (LUMODA, *game.PATH0_ARMS)


class Missing(Exception):
    """An input the report relies on is missing or old (stderr, exit 1; in a draft the section is skipped)."""

    def __init__(self, *items: str):
        super().__init__("; ".join(items))
        self.items = list(items)


# ---------------------------------------------------------------------------
# Format (the Size and pack report's rules)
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


def ratio(a, b, decimals_a: int = 0, decimals_b: int = 0) -> float | None:
    denominator = rnd(b, decimals_b)
    return rnd(a, decimals_a) / denominator if denominator else None


def mtry(x) -> float:
    return float(x) / 1e6


def value_text(kind: str, x) -> str:
    """The metric in its own format (kind `METRICS`)."""
    if _none(x):
        return "—"
    if kind == "t":
        return s(mtry(x), 2)
    if kind == "y":
        return pct(x, 2)
    if kind == "h":
        return s(x, 1)
    return s(x, 0)


def gap_text(kind: str, a, c) -> str:
    """c − a in the metric's format (money TRY m and percentages: two decimals + a one-decimal value rounded once)."""
    if _none(a) or _none(c):
        return "—"
    if kind == "t":
        return f"{signed(diff(mtry(a), mtry(c), 2), 2)} TRY m ({signed(diff1(mtry(a), mtry(c)), 1)})"
    if kind == "y":
        return f"{signed(diff(a, c, 2), 2)} pts ({signed(diff1(a, c), 1)})"
    if kind == "h":
        return f"{signed(diff(a, c, 1), 1)} weeks"
    return signed(diff(a, c, 0), 0)


def direction(x, plus: str, minus: str, same: str = "the same") -> str:
    return plus if x > 0 else minus if x < 0 else same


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
        print("Missing: " + "\n  ".join(e.items), file=sys.stderr)
        return 1, ""
    return 0, buffer.getvalue()


YEAR = re.compile(r"(?<![0-9A-Za-z])(?:19|20)\d{2}(?![0-9A-Za-z])")


def years(text: str) -> list[str]:
    """The years in the text (four digits 19xx / 20xx, not touching a letter or digit; season codes and digest
    strings are not caught). The report prints no year: the articles print no date and no year, nor do the
    report's lines that go into them."""
    return YEAR.findall(text)


def conservation(checks: list[tuple[str, bool]]) -> int:
    """Every check must hold; the failing ones raise AssertionError with their names. Returns the number of checks."""
    if not checks:
        raise AssertionError("conservation: no checks")
    failed = [name for name, ok in checks if not bool(ok)]
    if failed:
        raise AssertionError("conservation broken:\n  " + "\n  ".join(failed))
    return len(checks)


def day_text(g) -> str:
    """A day relative to the markdown day: −79 → "79 days before the markdown", 2 → "2 days after the markdown day
    (day 3 of the markdown)"."""
    g = int(g)
    return (f"{s(-g)} days before the markdown" if g < 0 else "the markdown day (day 1 of the markdown)" if g == 0
            else f"{s(g)} days after the markdown day (day {s(g + 1)} of the markdown)")


def wk(h) -> str:
    """A week number relative to the markdown week: 0, −8, +3."""
    return "0" if int(h) == 0 else signed(int(h))


def week_text(h) -> str:
    """A week relative to the markdown week: 0 → "the markdown week", −8 → "8 weeks before the markdown"."""
    if h is None:
        return "—"
    h = int(h)
    unit = "week" if abs(h) == 1 else "weeks"
    return ("the markdown week" if h == 0 else f"{s(-h)} {unit} before the markdown" if h < 0
            else f"{s(h)} {unit} after the markdown")


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


@dataclass
class ReportData:
    game: dict
    analysis: dict | None
    story: dict | None
    calibration: dict | None
    demo_file: dict | None
    scale: str = "full"
    draft: bool = False
    demo_bytes: int | None = None
    valid: set = field(default_factory=set)
    missing: list = field(default_factory=list)
    measure_code: str = ""


def _json(path: Path) -> dict | None:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def grid() -> list:
    """Every run the report expects: calibration (18) + path 0 (17) + paths (52) + ablation (4; Ruling R24)."""
    return game.grid_list("calibration") + game.grid_list(game.ALL) + game.grid_list("ablation")


IDENTITY_FIELDS = {"case": "case code digest", "code": "Initial allocation code digest", "data": "v4 data fingerprint",
                   "versions": "library versions"}


def run_identity() -> dict:
    """Today's code and data identity as a run's `meta.json` records it (`simulation.prepare`: `parameters.case`,
    `code`, `data`, `versions`) and the R24 arms' own code digest (`policy_ablation.CODE`; `parameters()["code"]`)."""
    return json.loads(json.dumps({
        "case": simulation.case_code_digest(), "code": engine.code_digest(), "data": engine.data_fingerprint(),
        "versions": {p: engine._version(p) for p in engine.VERSION_PACKAGES}, "ablation_code": policy_ablation.CODE}))


def _meta_field(meta: dict, name: str):
    return (meta.get("parameters") or {}).get(simulation.CASE) if name == "case" else meta.get(name)


def _identity_gap(meta: dict, arm: str, identity: dict) -> list[str]:
    """The fields of the run's meta that differ from today's identity (with their labels)."""
    gap = [label for a, label in IDENTITY_FIELDS.items() if _meta_field(meta, a) != identity[a]]
    if arm in game.ABLATION_ARMS:
        p = ((meta.get("policies") or {}).get("markdown") or {}).get("parameters") or {}
        if p.get("code") != identity["ablation_code"]:
            gap.append("policy_ablation code digest")
    return gap


def valid_runs(game_record: dict, measure_code: str, cache: Path, identity: dict) -> tuple[set, list]:
    """The grid's measured records standing in the cache; and the missing ones. A run is valid: measured in
    game.json with today's measure code, measured with its path's current Lumoda run (`lumoda_key` = that run's
    key), its cache folder stands with the same key and its `meta.json` was run with today's code, data and
    versions (`identity`: `run_identity()`; in the R24 arms their own code digests too). A partial rerun cannot
    bring records run with old code into the report this way."""
    runs = game_record.get("runs", {})
    ok, missing = set(), []
    for k in grid():
        e = runs.get(k.name)
        lum = runs.get(game.run_name(k.path, LUMODA)) or {}
        if e is None or "metrics" not in e:
            missing.append(f"game.json: no {k.name} (python -m markdown_calendar.game grid / calibration)")
        elif e.get("measure_code") != measure_code:
            missing.append(f"game.json: {k.name} not measured with today's measure code (python -m markdown_calendar.game measure)")
        elif e.get("lumoda_key") is None or e.get("lumoda_key") != lum.get("key"):
            missing.append(f"game.json: {k.name} not measured with its path's current Lumoda run (lumoda_key ≠ the key "
                           f"of {game.run_name(k.path, LUMODA)}; python -m markdown_calendar.game measure)")
        else:
            m = Path(cache) / f"{k.name}_{e['key'][:20]}" / "meta.json"
            meta = json.loads(m.read_text(encoding="utf-8")) if m.is_file() else {}
            if meta.get("key") != e["key"]:
                missing.append(f"cache: the {k.name} run {m.parent.name} is missing or its key differs")
            elif gap := _identity_gap(meta, k.arm, identity):
                missing.append(f"cache: the {k.name} run is old against today's code or data ({', '.join(gap)} differ; "
                               "python -m markdown_calendar.game grid)")
            else:
                ok.add(k.name)
    return ok, missing


def prepare(*, small: bool = False, draft: bool = False, output: Path | None = None, demo_path: Path | None = None,
            measure_code: str | None = None, analysis_code: str | None = None, story_code: str | None = None,
            cache: Path | None = None, identity: dict | None = None) -> ReportData:
    """Reads the inputs and checks their freshness. In the strict mode a missing or old input raises `Missing`; in a
    draft it is written into `ReportData.missing`. `game.json` is needed in both modes. `identity` is the runs'
    expected identity (default `run_identity()`; the tests give it)."""
    scale = "small" if small else "full"
    output = Path(output) if output is not None else (game.OUTPUT / "small" if small else game.OUTPUT)
    demo_path = (scenarios.SMALL_TARGET if small else scenarios.TARGET) if demo_path is None else Path(demo_path)
    cache = simulation.RUN_DIR if cache is None else Path(cache)
    code = game.measure_code() if measure_code is None else measure_code
    o = _json(output / "game.json")
    if o is None:
        raise Missing(f"no {output / 'game.json'}: first python -m markdown_calendar.game grid")
    problems = []
    if o.get("scale") != scale:
        problems.append(f"game.json is at scale {o.get('scale')} (expected {scale})")
    valid, missing = valid_runs(o, code, cache, run_identity() if identity is None else identity)
    problems += missing
    a = _json(output / "analysis.json")
    if a is None:
        problems.append("no analysis.json (python analysis.py)")
    else:
        if a.get("code") != (analysis.code_digest() if analysis_code is None else analysis_code):
            problems.append("analysis.json not written with today's code (python analysis.py)")
        if a.get("scale") != scale:
            problems.append(f"analysis.json is at scale {a.get('scale')}")
        lum0 = (o.get("runs", {}).get(LUMODA) or {}).get("key")
        if a.get("lumoda_key") is None or a.get("lumoda_key") != lum0:
            problems.append("analysis.json is not from this game.json's path 0 Lumoda run (python analysis.py)")
    h = _json(output / "story.json")
    if h is None:
        problems.append("no story.json (python -m markdown_calendar.story)")
    else:
        if h.get("code") != (story.code_digest() if story_code is None else story_code):
            problems.append("story.json not written with today's code (python -m markdown_calendar.story)")
        if h.get("scale") != scale:
            problems.append(f"story.json is at scale {h.get('scale')}")
    k = _json(output / "calibration.json")
    if k is None:
        problems.append("no calibration.json (python -m markdown_calendar.game calibration)")
    elif k.get("measure_code") != code or k.get("scale") != scale:
        problems.append("calibration.json not with today's measure code or not at this scale "
                        "(python -m markdown_calendar.game calibration)")
    demo = _json(demo_path)
    if demo is None:
        problems.append(f"no {demo_path.name} (python scenarios.py)")
    if small:
        problems.append("SMALL scale: a development output")
    if problems and not (draft or small):
        raise Missing(*problems)
    return ReportData(game=o, analysis=a, story=h, calibration=k, demo_file=demo, scale=scale, draft=draft or small,
                      demo_bytes=demo_path.stat().st_size if demo is not None else None, valid=valid, missing=problems,
                      measure_code=code)


# ---------------------------------------------------------------------------
# Shortcuts
# ---------------------------------------------------------------------------


def R(v, name: str) -> dict:
    """The record of a measured run valid in the cache; else `Missing`."""
    if name not in v.valid:
        raise Missing(f"run {name}")
    return v.game["runs"][name]


def name_(path: int, arm: str, season: str | None = None) -> str:
    return game.run_name(path, LUMODA) if arm == LUMODA else game.run_name(path, arm, season)


def M(v, arm: str, season: str, path: int = 0) -> dict:
    """(path, arm, season) metrics; with season `total` `totals[path][arm]` (the sum of two runs)."""
    if season == TOTAL:
        if arm == LUMODA:
            R(v, name_(path, LUMODA))
        else:
            for z in SEASONS:
                R(v, name_(path, arm, z))
        t = ((v.game.get("totals") or {}).get(str(path)) or {}).get(arm)
        if t is None:
            raise Missing(f"total path {path} {arm}")
        return t["metrics"]
    if arm == LUMODA:
        return R(v, name_(path, LUMODA))["metrics"][season]
    return R(v, name_(path, arm, season))["metrics"]


def A(v) -> dict:
    if v.analysis is None:
        raise Missing("analysis.json")
    return v.analysis


def H(v) -> dict:
    if v.story is None:
        raise Missing("story.json")
    return v.story


def arm_label(arm: str) -> str:
    return ARM_LABELS.get(arm, arm)


def contribution_mtry(v, arm, season, path=0) -> float:
    return rnd(mtry(M(v, arm, season, path)["contribution"]), 2)


def cgap(v, a: str, c: str, season: str, path: int = 0) -> float:
    """c − a season contribution, million TRY, two decimals (from the printed levels)."""
    return diff(mtry(M(v, a, season, path)["contribution"]), mtry(M(v, c, season, path)["contribution"]), 2)


def cgap_text(x2: float) -> str:
    return f"{signed(x2, 2)} TRY m ({signed(one_decimal(x2), 1)})"


# ---------------------------------------------------------------------------
# DATA
# ---------------------------------------------------------------------------


GHOST_STOCK_ALLOWANCE = 450      # publishing's ghost stock record: 150 rows × at most 3 units (v4 kirlet; DATA ↔ PATH 0)


def within_dirty_allowance(published: float, lumoda: float) -> bool:
    """The published store stock = path 0 Lumoda's + ghost stock: a dirty record only adds, `0 ≤ gap ≤ 450`."""
    return 0 <= float(published) - float(lumoda) <= GHOST_STOCK_ALLOWANCE


def _funnel_lines(h: dict, ob: dict) -> None:
    o = ob["metrics"]
    print(f"  supply {s(h['supply'])} units = initial {s(h['supply_initial'])} + RPT {s(h['supply_rpt'])} (RPT to "
          f"{s(h['rpt_options'])} options); cost value {s(mtry(h['supply_cost']), 2)} TRY m")
    print(f"  before Lumoda's markdown window (up to markdown − 28) positive sales {s(h['sales_full'])} units; in the "
          f"early markdown window (markdown − 28 → markdown) {s(h['sales_early'])} units; up to the markdown start "
          f"{s(h['sales_before'])} units")
    print(f"  in the markdown period (markdown → exit) {s(h['sales_markdown'])} units, net revenue "
          f"{s(mtry(h['revenue_markdown']), 2)} TRY m, price per unit ÷ list price {pct_of(h['markdown_price_share'])}")
    print(f"  to the outlet {s(h['outlet_transfer'])} units; in the outlet stores in 84 days {s(h['outlet_sales'])} units "
          f"sold, net revenue {s(mtry(h['outlet_revenue']), 2)} TRY m, price per unit ÷ list price "
          f"{pct_of(h['outlet_price_share'])}")
    print(f"  options whose RPT was delivered after markdown − 28: {s(h['rpt_late_options'])} options, "
          f"{s(h['rpt_late_units'])} units")
    print("  by the metrics definition (PATH 0's Lumoda, the same function; Ruling R21; the articles' only definition):")
    print(f"    markdown TRY {s(mtry(o['markdown_try']), 2)} TRY m (launch → exit, the mainline and online lane rows with "
          f"a rate > 0, before returns; online {s(mtry(o['markdown_try_online']), 2)} TRY m); outlet discount "
          f"{s(mtry(o['outlet_discount_try']), 2)} TRY m (the outlet lane, exit → exit + 84)")
    print(f"    left 7 days before the exit {s(o['exit_left_units'])} units (in stores {s(o['exit_left_store_units'])}, in "
          f"the DC {s(o['exit_left_dc_units'])}); list value {s(mtry(o['exit_left_list_value']), 2)} TRY m, cost value "
          f"{s(mtry(o['exit_left_cost']), 2)} TRY m; dead stock in the DC at exit + 120 days {s(o['dead_stock_units'])} "
          f"units, cost value {s(mtry(o['dead_stock_cost']), 2)} TRY m")


def _ob(a: dict, z: str) -> dict:
    ob = a["seasons"][z].get("metrics")
    if ob is None:
        raise Missing(f"analysis.json {z} metrics block (python analysis.py)")
    return ob


def data_section(v, ek) -> None:
    a = A(v)
    print(f"  source: {'the published v4 DuckDB (the data the analyst sees)' if a['source'] == game.PUBLISHED else a['source']}; "
          "the season's Collection options; no hidden truth. Markdown TRY, the outlet discount, the stock left, the dead "
          "stock and the STR quartiles by the metrics definition from path 0's Lumoda run (the clean form of the "
          "published v4)")
    for z in SEASONS:
        d = a["seasons"].get(z)
        if d is None:
            raise Missing(f"analysis.json {z}")
        h, ob = d["funnel"], _ob(a, z)
        sub(f"{SEASON_LABELS[z]}: the end-of-season funnel ({s(h['options'])} options)")
        _funnel_lines(h, ob)
        km = d["steps"]
        print("  Lumoda's deepest rate (options): " + " · ".join(
            f"{pct_of(float(x), 0)} {s(n)}" for x, n in km["distribution"].items())
              + f"; with a rate before the markdown day {s(km['early_marked_down'])} options, before markdown − 28 "
              f"{s(km['marked_down_before_lumoda'])}")
        st = ob["str"]
        print(f"  markdown-start STR (100 × sales up to the markdown start ÷ supply): p10 {pct(st['p10'])}, median "
              f"{pct(st['p50'])}, p90 {pct(st['p90'])}")
        _table(["quartile", "options", "STR range", "left at exit", "share of the leftover", "markdown TRY", "dead stock"],
               [[str(c["quartile"]), s(c["options"]), f"{pct(c['str_low'])}–{pct(c['str_high'])}", s(c["left"]),
                 pct_of(c["left_share"]), f"{s(mtry(c['markdown_try']), 2)} TRY m", s(c["dead_stock"])]
                for c in ob["quartiles"]])
        print(f"  the share of the exit leftover in the lower half of the markdown-start STR (quartiles 1 and 2) "
              f"{pct_of(ob['low_half_left_share'])}")
        wk_ = d["weekly"]
        print("  weekly positive sales (from 8 weeks before the markdown to the exit): " + " · ".join(
            f"{wk(r['week'])}: {s(r['units'])}" for r in wk_))
        o = ob["metrics"]
        ek += [(f"DATA {z}: quartile option counts = options", sum(c["options"] for c in ob["quartiles"]) == h["options"]
                and o["option_count"] == h["options"]),
               (f"DATA {z}: step distribution = options", sum(km["distribution"].values()) == h["options"]),
               (f"DATA {z}: supply = initial + RPT", abs(h["supply"] - h["supply_initial"] - h["supply_rpt"]) < 1e-6),
               (f"DATA {z}: published supply = path 0 Lumoda supply", abs(h["supply"] - o["supply_units"]) < 1e-6),
               (f"DATA {z}: published leftover and dead stock = path 0 Lumoda's (a dirty-record allowance in store stock)",
                within_dirty_allowance(h["left_store"], o["exit_left_store_units"])
                and abs(h["left_dc"] - o["exit_left_dc_units"]) < 1e-6
                and abs(h["dead_stock"] - o["dead_stock_units"]) < 1e-6)]
    for z in a["analysis_seasons"]:
        lu = R(v, LUMODA)["metrics"].get(z)
        if lu is None:
            continue
        ob = _ob(a, z)
        ek.append((f"DATA {z}: analysis.json's metrics block equals game.json's PATH 0 Lumoda record (the same function, "
                   f"the same run; not an independent check: {', '.join(analysis.METRIC_FIELDS)})",
                   all(abs(ob["metrics"][k] - lu[k]) < 1e-6 for k in analysis.METRIC_FIELDS)))
        lc = R(v, LUMODA)["quartiles"][z]
        ek.append((f"DATA {z}: analysis.json's quartiles equal game.json's PATH 0 Lumoda quartiles",
                   len(lc) == len(ob["quartiles"]) and all(
            abs(c["contribution"] - l["contribution"]) < 1e-6 and abs(c["markdown_try"] - l["markdown_try"]) < 1e-6
            and abs(c["left"] - l["exit_left_units"]) < 1e-6 for c, l in zip(ob["quartiles"], lc))))
    sub(f"range over {s(len(a['analysis_seasons']))} seasons (" + ", ".join(a["analysis_seasons"]) + ")")
    thirty = [a["seasons"][z]["steps"]["distribution"].get("0.30", 0) for z in a["analysis_seasons"]]
    seventy = [a["seasons"][z]["steps"]["distribution"].get("0.70", 0) for z in a["analysis_seasons"]]
    best = [rnd(mtry(_ob(a, z)["quartiles"][3]["markdown_try"]), 2) for z in a["analysis_seasons"]]
    low_half = [rnd(100 * _ob(a, z)["low_half_left_share"], 1) for z in a["analysis_seasons"]]
    print(f"  options staying at 30% to the exit {s(min(thirty))}–{s(max(thirty))}; reaching 70% "
          f"{s(min(seventy))}–{s(max(seventy))}")
    print(f"  the best quartile's markdown TRY (metrics) {s(min(best), 2)}–{s(max(best), 2)} TRY m; the leftover's share "
          f"in the lower half {s(min(low_half), 1)}%–{s(max(low_half), 1)}%")


# ---------------------------------------------------------------------------
# ELASTICITY
# ---------------------------------------------------------------------------


def _learning(v, path: int, season: str) -> dict:
    g = ((v.game.get("paths") or {}).get(str(path)) or {}).get("learning", {}).get(season)
    if g is None:
        raise Missing(f"game.json paths[{path}] learning {season}")
    return g


def elasticity_section(v, ek) -> None:
    sub("learnt ε̂ (path 0, with the rows before the test season's earliest decision day) and the true ε (hidden; the "
        "cell ε weighted by the Lumoda run's markdown-period sales)")
    for z in SEASONS:
        g = _learning(v, 0, z)
        print(f"  {SEASON_LABELS[z]}: plain regression {s(g['eps_plain'], 3)} · markdown {s(g['eps_markdown']['*'], 3)} · "
              f"promotion {s(g['eps_promotion']['*'], 3)} · true {s(g['true_eps']['*'], 3)} (pool \"*\"); salvage "
              f"value {s(g['salvage'], 3)} × list price; returns store {pct_of(g['returns']['store'])}, online "
              f"{pct_of(g['returns']['online'])}")
        categories = ordering.sort_values((k for k in g["eps_promotion"] if k != "*"), "category")
        _table(["category", "markdown", "promotion", "true"],
               [[u, s(g["eps_markdown"].get(u), 3), s(g["eps_promotion"].get(u), 3), s(g["true_eps"].get(u), 3)]
                for u in categories])
    h = H(v)
    e = h["elasticity"]
    t = h["jumpsuits"]["many"]
    sub(f"one-option calculation: {e['option_id']} ({t['model_name']}, {t['colour']}), decision day "
        f"({week_text(e['weeks_to_markdown'])}), path 0")
    print(f"  sellable stock {s(e['sellable'])} units; forecast full-price demand to the exit {s(e['demand'])} units "
          f"(demand ÷ stock {s(ratio(e['demand'], e['sellable']), 3)}); list price TRY {s(e['list_price'], 2)}; salvage "
          f"{s(e['salvage'], 3)}")
    _table(["ε source", "ε", "clearance markdown (1 − r = (demand ÷ stock)^(1/ε))", "on the ladder", "DP first week",
            "DP deepest", "DP expected leftover", "DP expected revenue"],
           [[r["name"], s(r["eps"], 3), pct_of(r["clearance_raw"]), pct_of(r["clearance_step"], 0), pct_of(r["dp_rate"], 0),
             pct_of(max(r["dp_path"]) if r["dp_path"] else None, 0), s(r["dp_left"]), f"{s(mtry(r['dp_revenue']), 2)} TRY m"]
            for r in e["eps_rows"]])
    for r in e["eps_rows"]:
        print(f"  {r['name']}: the DP's weekly path " + " ".join(pct_of(x, 0) for x in r["dp_path"]))
    print("  the arms' decisions on the same day (log): " + " · ".join(
        f"{arm_label(k)} {pct_of(x, 0)}" for k, x in e["arm_decisions"].items() if x is not None))
    r = {x["name"]: x for x in e["eps_rows"]}
    if r["plain"]["dp_rate"] == 0 and r["plain"]["eps"] < 1:
        print(f"  the plain ε ({s(r['plain']['eps'], 3)}) is below 1: a markdown lowers the expected revenue, the DP does "
              "not mark down")
    for arm, d in e["checks"].items():
        print(f"  decision-moment check ({arm_label(arm)} log): sellable stock the same in {s(d['sellable_equal'])}/"
              f"{s(d['sellable_options'])} options; in the scene option rate, forecast sales, expected leftover "
              f"{'the same' if d['equal'] else 'DIFFERENT'}")
        ek.append((f"ELASTICITY: the decision moment reproduces the {arm} log", d["equal"]))
    tr, op = M(v, "opt_trap", TOTAL), M(v, "opt", TOTAL)
    dk = cgap(v, "opt", "opt_trap", TOTAL)
    dm = diff(mtry(op["markdown_try"]), mtry(tr["markdown_try"]), 2)
    di = diff(op["marked_down_options"], tr["marked_down_options"])
    em, ec = _learning(v, 0, "SS25")["eps_markdown"]["*"], _learning(v, 0, "SS25")["eps_promotion"]["*"]
    question(4, f"Wrong elasticity (from markdown): how much does it spoil the decision, in which direction? Over both "
                f"seasons opt_trap − opt contribution {cgap_text(dk)}; markdown TRY {signed(dm, 2)} TRY m "
                f"({signed(one_decimal(dm), 1)}), marked-down options {signed(di)}: "
                f"{direction(-dm, 'less markdown', 'more markdown', 'the same markdown')}"
                + (" (the two signs disagree: markdown TRY and marked-down options move apart)" if dm * di < 0 else "")
                + f" (SS25 ε̂ markdown {s(em, 3)} "
                f"{'<' if rnd(em, 3) < rnd(ec, 3) else '>' if rnd(em, 3) > rnd(ec, 3) else '='} promotion {s(ec, 3)}); "
                f"on one option the markdown ε makes the DP propose {pct_of(r['markdown']['dp_rate'], 0)} in the first "
                f"week, the promotion ε {pct_of(r['promotion']['dp_rate'], 0)}")


# ---------------------------------------------------------------------------
# CALIBRATION
# ---------------------------------------------------------------------------


def calibration_section(v, ek) -> None:
    k = v.calibration
    if k is None:
        raise Missing("calibration.json")
    cal = constants.CALIBRATION_SEASONS
    lu = {z: M(v, LUMODA, z) for z in cal}
    lu_total = sum(rnd(mtry(lu[z]["contribution"]), 2) for z in cal)
    print(f"  criterion: the sum of the season contribution of the two calibration seasons ({', '.join(cal)}); path 0, "
          f"with path 0 Lumoda's RPT schedule; Lumoda's contribution " + " · ".join(
              f"{z} {s(mtry(lu[z]['contribution']), 2)}" for z in cal)
          + f" · total {s(lu_total, 2)} TRY m")
    for arm, name, label in (("rule", "alpha", "α"), ("uniform", "rate", "rate")):
        sub(f"{arm_label(arm)} ({label}); TRY m")
        r = k[arm]
        rows = []
        for t in r["table"]:
            total = sum(rnd(mtry(t[z]), 2) for z in cal)
            rows.append([s(t["value"], 2) if arm == "rule" else pct_of(t["value"], 0)] + [s(mtry(t[z]), 2) for z in cal]
                        + [s(total, 2), signed(rnd(total - lu_total, 2), 2), "yes" if t["valid"] else "no"])
            for z in cal:
                ek.append((f"CALIBRATION: {t['runs'][cal.index(z)]} = game.json", abs(
                    R(v, t["runs"][cal.index(z)])["metrics"]["contribution"] - t[z]) < 1e-6))
        _table([label] + list(cal) + ["total", "− Lumoda", "valid"], rows)
        chosen = r[name]
        print(f"  chosen {label} {s(chosen, 2) if arm == 'rule' else pct_of(chosen, 0)}"
              + ("; at the grid's edge" if r["at_grid_edge"] else ""))
        used = [R(v, name_(0, x, z))["parameters"].get(name) for z in SEASONS
                for x in ((arm, *game.ABLATION_ARMS) if arm == "rule" else (arm,))]
        ek.append((f"CALIBRATION: the test arm {arm} (in the rule the decomposition arms too) ran with the chosen {label}",
                   all(x is not None and abs(float(x) - float(chosen)) < 1e-9 for x in used)))


# ---------------------------------------------------------------------------
# PATH 0
# ---------------------------------------------------------------------------


def _metric_table(v, season: str) -> None:
    arms = list(PATH0)
    oo = {k: M(v, k, season) for k in arms}
    _table(["metric (TRY m, %, units)"] + [arm_label(k) for k in arms],
           [[label] + [value_text(kind, oo[k].get(name)) for k in arms] for name, label, kind in METRICS])


def path0_section(v, ek) -> None:
    print("Path 0 = the published world (the same customer flow). The arms compete with the same goods (RPT on Lumoda's "
          "schedule, the same initial allocation; CONSERVATION). A run is one test season; both seasons are the sum of "
          "two runs.")
    kind = {name: t for name, _, t in METRICS}
    for z in (*SEASONS, TOTAL):
        sub(f"{SEASON_LABELS[z]}: all metrics")
        _metric_table(v, z)
        sub(f"{SEASON_LABELS[z]}: the gap to Lumoda (arm − Lumoda)")
        lu = M(v, LUMODA, z)
        for arm in game.PATH0_ARMS:
            o = M(v, arm, z)
            print(f"  {arm_label(arm)}: " + " · ".join(
                f"{label.strip()} {gap_text(kind[name], lu[name], o[name])}" for name, label, _ in METRICS
                if name in GAP_METRICS))
    mw = H(v).get("markdown_weeks") or {}
    for z in SEASONS:
        sub(f"{SEASON_LABELS[z]}: the distribution of the first markdown week (options; weeks relative to the markdown "
            "week; story.json)")
        weeks = sorted({int(h) for k in PATH0 for h in (mw.get(k, {}).get(z) or {}).get("week", {})})
        rows = []
        for k in PATH0:
            d = (mw.get(k) or {}).get(z)
            if d is None:
                raise Missing(f"story.json markdown weeks {k} {z}")
            rows.append([arm_label(k)] + [s(d["week"].get(str(h), 0)) for h in weeks] + [s(d["none"])])
            ek.append((f"PATH 0 {z} {k}: first markdown week distribution = options",
                       sum(d["week"].values()) + d["none"] == M(v, k, z)["option_count"]
                       and d["options"] - d["none"] == M(v, k, z)["marked_down_options"]))
        _table(["arm"] + [wk(h) for h in weeks] + ["not marked down"], rows)
    sub("contribution gaps between arms (both seasons; TRY m)")
    for a_, c_ in (("uniform", LUMODA), ("rule", LUMODA), ("opt", "rule"), ("opt", LUMODA), ("oracle", "opt"),
                   ("oracle", LUMODA), ("opt_trap", "opt"), ("opt", "opt_calendar")):
        print(f"  {arm_label(a_)} − {arm_label(c_)}: " + " · ".join(
            f"{SEASON_LABELS[z]} {cgap_text(cgap(v, c_, a_, z))}" for z in (*SEASONS, TOTAL)))
    # The headline questions
    d1 = {z: cgap(v, "uniform", LUMODA, z) for z in (*SEASONS, TOTAL)}
    question(1, f"Is Lumoda's rule better than a flat markdown (the best uniform rate, "
                f"{pct_of(R(v, name_(0, 'uniform', 'SS25'))['parameters']['rate'], 0)})? Lumoda − uniform contribution: "
                + " · ".join(f"{SEASON_LABELS[z]} {cgap_text(d1[z])}" for z in (*SEASONS, TOTAL))
                + f": over both seasons {direction(d1[TOTAL], 'better', 'worse')}")
    d3 = cgap(v, "rule", "opt", TOTAL)
    ko = cgap(v, LUMODA, "opt", TOTAL)
    kk = cgap(v, LUMODA, "oracle", TOTAL)
    share = ko / kk if kk > 0 else None
    question(3, f"How much does the optimisation beat the rule, how much of the gap to the oracle does it close? Opt − rule "
                f"{cgap_text(d3)}; opt − Lumoda {cgap_text(ko)}, oracle − Lumoda {cgap_text(kk)}"
                + (f": the share of the Lumoda–oracle gap opt closes {pct_of(share)}" if share is not None else "")
                + ("; the oracle is below opt" if kk < ko else ""))
    op = M(v, "opt", TOTAL)
    dm = diff(mtry(lu["markdown_try"]), mtry(op["markdown_try"]), 2)
    dc = diff(mtry(lu["total_revenue"]), mtry(op["total_revenue"]), 2)
    question(6, f"Does the right policy raise revenue while it raises markdown TRY? Opt − Lumoda (both seasons): markdown TRY "
                f"{signed(dm, 2)} TRY m ({signed(one_decimal(dm), 1)}), total revenue {signed(dc, 2)} TRY m "
                f"({signed(one_decimal(dc), 1)}): markdown TRY {direction(dm, 'rises', 'falls')}, revenue "
                f"{direction(dc, 'rises', 'falls')}" + ("; both rise together" if dm > 0 and dc > 0 else ""))
    for z in (*SEASONS, TOTAL):
        supply = M(v, LUMODA, z)["supply_units"]
        ek.append((f"PATH 0 {z}: the supply in every arm is Lumoda's", all(
            M(v, k, z)["supply_units"] == supply for k in game.PATH0_ARMS)))


# ---------------------------------------------------------------------------
# DECOMPOSITION
# ---------------------------------------------------------------------------


def decomposition_section(v, ek) -> None:
    print("Decomposition (spec §3.4): the value of two freedoms from opt_calendar (the calendar: none before the markdown "
          "day, then everyone ≥ 30%). To whom = opt_no_early − opt_calendar (exempting the good seller from markdown: no "
          "floor); when = opt_floor − opt_calendar (starting 8 weeks early: with the floor); both = opt − opt_calendar; "
          "interaction = both − to whom − when; how deep = opt_calendar − uniform (the same calendar, depth by option). "
          "Season contribution, TRY m.")
    result = {}
    for z in (*SEASONS, TOTAL):
        whom = cgap(v, "opt_calendar", "opt_no_early", z)
        when = cgap(v, "opt_calendar", "opt_floor", z)
        both = cgap(v, "opt_calendar", "opt", z)
        inter = rnd(both - whom - when, 2)
        deep = cgap(v, "uniform", "opt_calendar", z)
        route_a = cgap(v, "opt_no_early", "opt", z)
        route_b = cgap(v, "opt_floor", "opt", z)
        result[z] = (whom, when, both, inter, deep)
        sub(SEASON_LABELS[z])
        print(f"  to whom {cgap_text(whom)} · when {cgap_text(when)} · both {cgap_text(both)} · interaction "
              f"{cgap_text(inter)} · how deep {cgap_text(deep)}")
        print(f"  route A (to whom first): calendar → no_early {cgap_text(whom)}, no_early → opt {cgap_text(route_a)}; "
              f"route B (when first): calendar → floor {cgap_text(when)}, floor → opt {cgap_text(route_b)}")
        for name, label in (("markdown_try", "markdown TRY"), ("dead_stock_units", "dead stock")):
            kind = "t" if name == "markdown_try" else "a"
            t_ = M(v, "opt_calendar", z)
            print(f"  {label}: to whom {gap_text(kind, t_[name], M(v, 'opt_no_early', z)[name])} · when "
                  f"{gap_text(kind, t_[name], M(v, 'opt_floor', z)[name])} · both {gap_text(kind, t_[name], M(v, 'opt', z)[name])}")
        ek.append((f"DECOMPOSITION {z}: route A sum = both", abs(rnd(whom + route_a, 2) - both) <= 0.011))
        ek.append((f"DECOMPOSITION {z}: route B sum = both", abs(rnd(when + route_b, 2) - both) <= 0.011))
    rule_decomposition(v, ek)
    whom, when, both, inter, deep = result[TOTAL]
    question(5, f"What does staying tied to the calendar cost; what do to whom / when / how deep say? Over both seasons "
                f"opt − opt_calendar {cgap_text(both)} (the calendar's cost); to whom {cgap_text(whom)}, when "
                f"{cgap_text(when)}, interaction {cgap_text(inter)}; how deep (opt_calendar − uniform) {cgap_text(deep)}; "
                "the larger freedom " + ("to whom" if whom > when else "when" if when > whom else "both equal"))


def rule_decomposition(v, ek) -> None:
    """The source of the coverage rule's gain (Ruling R24; path 0, the two decomposition arms): Lumoda →
    rule_calendar (the rule's value on the calendar: the same window, the coverage measure) → rule (when: starting
    early); rule_no_dc → rule (the DC: seeing the DC and the open orders)."""
    sub("the coverage rule (Ruling R24): Lumoda → rule_calendar → rule and rule_no_dc → rule; season contribution, TRY m")
    print("  rule_calendar = rule with the markdown day as its decision window (does not start early); rule_no_dc = rule "
          "with the stock only shelf + in transit (no DC and no open orders: an approximation of Lumoda measuring STR by "
          "what went to the stores)")
    result = {}
    for z in (*SEASONS, TOTAL):
        calendar_value = cgap(v, LUMODA, "rule_calendar", z)
        when = cgap(v, "rule_calendar", "rule", z)
        dc = cgap(v, "rule_no_dc", "rule", z)
        total_ = cgap(v, LUMODA, "rule", z)
        result[z] = (calendar_value, when, dc, total_)
        print(f"  {SEASON_LABELS[z]}: rule − Lumoda {cgap_text(total_)} = Lumoda → rule_calendar {cgap_text(calendar_value)}"
              f" + rule_calendar → rule (when) {cgap_text(when)}; the DC (rule − rule_no_dc) {cgap_text(dc)}")
        ru, rc, rd = (M(v, k, z) for k in ("rule", "rule_calendar", "rule_no_dc"))
        print(f"    markdown TRY: rule {s(mtry(ru['markdown_try']), 2)}, rule_calendar {s(mtry(rc['markdown_try']), 2)}, "
              f"rule_no_dc {s(mtry(rd['markdown_try']), 2)} TRY m · dead stock {s(ru['dead_stock_units'])} / "
              f"{s(rc['dead_stock_units'])} / {s(rd['dead_stock_units'])} · marked-down options "
              f"{s(ru['marked_down_options'])} / {s(rc['marked_down_options'])} / {s(rd['marked_down_options'])} · first "
              f"markdown week median {s(ru['first_markdown_week_median'], 1)} / {s(rc['first_markdown_week_median'], 1)} / "
              f"{s(rd['first_markdown_week_median'], 1)}")
        ek.append((f"DECOMPOSITION {z}: Lumoda → rule_calendar → rule sum = rule − Lumoda",
                   abs(rnd(calendar_value + when, 2) - total_) <= 0.011))
        supply = M(v, LUMODA, z)["supply_units"]
        ek.append((f"DECOMPOSITION {z}: the supply in the rule's decomposition arms is Lumoda's",
                   M(v, "rule_calendar", z)["supply_units"] == supply and M(v, "rule_no_dc", z)["supply_units"] == supply))
    calendar_value, when, dc, total_ = result[TOTAL]
    lu, ru = M(v, LUMODA, TOTAL), M(v, "rule", TOTAL)
    dd = diff(lu["exit_left_dc_units"], ru["exit_left_dc_units"])
    dst = diff(lu["exit_left_store_units"], ru["exit_left_store_units"])
    larger = ("starting early" if when > dc else "seeing the DC" if dc > when else "both equal")
    question(2, f"How much does the coverage rule beat Lumoda, where does its gain come from? Rule − Lumoda contribution "
                f"{cgap_text(total_)} (both seasons; {direction(total_, 'beats', 'does not beat')}); the value of starting "
                f"early (rule − rule_calendar) {cgap_text(when)}, the value of seeing the DC (rule − rule_no_dc) "
                f"{cgap_text(dc)}, the value of the coverage measure on the calendar (rule_calendar − Lumoda) "
                f"{cgap_text(calendar_value)}; the larger of the two {larger}; first markdown week median rule "
                f"{s(ru['first_markdown_week_median'], 1)}, Lumoda {s(lu['first_markdown_week_median'], 1)}; left in the DC "
                f"at exit {signed(dd)} units, in stores {signed(dst)} units")


# ---------------------------------------------------------------------------
# QUARTILES
# ---------------------------------------------------------------------------


def _quartiles(v, arm: str, season: str, path: int = 0) -> list[dict]:
    if arm == LUMODA:
        return R(v, name_(path, LUMODA))["quartiles"][season]
    return R(v, name_(path, arm, season))["quartiles"]


def quartile_section(v, ek) -> None:
    print("Quartiles by Lumoda's (path 0) markdown-start STR (1 the lowest, 4 the highest); every arm is measured on the "
          "same option sets. Gain = the arm's season contribution in the quartile − Lumoda's (TRY m).")
    arms = list(game.PATH0_ARMS)
    total = {k: [0.0] * 4 for k in arms}
    for z in SEASONS:
        lu = _quartiles(v, LUMODA, z)
        sub(f"{SEASON_LABELS[z]}: STR ranges " + " · ".join(
            f"{c['quartile']}: {pct(c['str_low'])}–{pct(c['str_high'])} ({s(c['option_count'])} options)" for c in lu))
        rows = []
        for k in arms:
            kc = _quartiles(v, k, z)
            f = [diff(mtry(lu[i]["contribution"]), mtry(kc[i]["contribution"]), 2) for i in range(4)]
            total[k] = [rnd(t + x, 2) for t, x in zip(total[k], f)]
            rows.append([arm_label(k)] + [signed(x, 2) for x in f] + [signed(cgap(v, LUMODA, k, z), 2)])
            ek.append((f"QUARTILES {z} {k}: the sum of the quartile contributions = the arm's contribution",
                       abs(sum(c["contribution"] for c in kc) - M(v, k, z)["contribution"]) < 1.0))
        _table(["arm", "quartile 1", "2", "3", "4", "the arm's contribution gap (PATH 0)"], rows)
        o = _quartiles(v, "opt", z)
        print("  opt − Lumoda markdown TRY: " + " · ".join(
            f"{i + 1}: {gap_text('t', lu[i]['markdown_try'], o[i]['markdown_try'])}" for i in range(4)))
        print("  opt − Lumoda dead stock: " + " · ".join(
            f"{i + 1}: {gap_text('a', lu[i]['dead_stock_units'], o[i]['dead_stock_units'])}" for i in range(4)))
        print("  options opt does not mark down: " + " · ".join(
            f"{i + 1}: {s(o[i]['option_count'] - o[i]['marked_down_options'])}" for i in range(4)))
    sub("both seasons (the sum of the two seasons' gaps in a quartile)")
    _table(["arm", "quartile 1", "2", "3", "4", "the arm's contribution gap (PATH 0)"],
           [[arm_label(k)] + [signed(x, 2) for x in total[k]] + [signed(cgap(v, LUMODA, k, TOTAL), 2)] for k in arms])
    t = total["opt"]
    best = max(range(4), key=lambda i: (t[i], -i))
    whole = cgap(v, LUMODA, "opt", TOTAL)
    share = t[best] / whole if whole > 0 else None
    op = M(v, "opt", TOTAL)
    exempt = int(op["option_count"] - op["marked_down_options"])
    whom = cgap(v, "opt_calendar", "opt_no_early", TOTAL)
    question(7, "Which STR quartile does the gain come from; what does exempting the good seller from markdown earn? Opt − "
                "Lumoda over both seasons quartile by quartile " + " · ".join(f"{i + 1}: {signed(x, 2)}" for i, x in enumerate(t))
                + f" TRY m; the largest gain in quartile {best + 1}"
                + (f" (its ratio to the opt − Lumoda gap {pct_of(share)})" if share is not None else "")
                + f"; opt never marks down {s(exempt)} options (their markdown-start STR {pct(op['exempt_markdown_start_str'])}); "
                f"the value of the exemption (to whom: opt_no_early − opt_calendar) {cgap_text(whom)}")


# ---------------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------------


def current_paths(v) -> list[int]:
    """The paths whose every run is valid (0 always first)."""
    out = []
    for p in (0, *game.PATHS):
        names = [name_(p, LUMODA)] + [name_(p, k, z) for k in game.PATH_ARMS for z in SEASONS]
        if all(a in v.valid for a in names):
            out.append(p)
    return out


def paths_section(v, ek) -> None:
    ps = current_paths(v)
    if 0 not in ps:
        raise Missing("path 0 runs")
    every = (0, *game.PATHS)
    print(f"{s(len(every))} demand paths (the Initial allocation pattern): path 0 the published world, path p > 0 another "
          "customer flow in the same world; learning from that path's Lumoda run, the oracle from the same world's truth. "
          "Gap = arm − that path's Lumoda, season contribution, TRY m (from the printed two-decimal levels).")
    if len(ps) < len(every):
        print(f"  [missing paths: {', '.join(str(p) for p in every if p not in ps)}]")
    pl = v.game.get("paths", {})
    for p in ps:
        g = pl.get(str(p), {})
        seed = R(v, name_(p, LUMODA)).get("demand_seed")
        lt = g.get("learning", {})
        print(f"  path {p}: demand seed {seed if seed is not None else 'published'} · ε̂ promotion "
              + " · ".join(f"{z} {s(lt.get(z, {}).get('eps_promotion', {}).get('*'), 3)}" for z in SEASONS)
              + " · ε̂ markdown " + " · ".join(f"{z} {s(lt.get(z, {}).get('eps_markdown', {}).get('*'), 3)}" for z in SEASONS))
    for z in (*SEASONS, TOTAL):
        sub(f"{SEASON_LABELS[z]} (paths {' · '.join(map(str, ps))}; min / median / max; k/n ahead = gap > 0)")
        for k in game.PATH_ARMS:
            f = [cgap(v, LUMODA, k, z, p) for p in ps]
            print(f"  {arm_label(k):<11}" + " · ".join(signed(x, 2) for x in f)
                  + f"  | min {signed(min(f), 2)} · median {signed(rnd(statistics.median(f), 2), 2)} · max "
                    f"{signed(max(f), 2)} · {sum(x > 0 for x in f)}/{len(f)} ahead")
    sub("arm pairs (both seasons; a − b; k/n a ahead)")
    for a_, c_ in (("opt", "rule"), ("opt", "opt_trap"), ("opt", "opt_calendar"), ("oracle", "opt"), ("rule", "uniform")):
        f = [cgap(v, c_, a_, TOTAL, p) for p in ps]
        print(f"  {arm_label(a_)} − {arm_label(c_)}: " + " · ".join(signed(x, 2) for x in f)
              + f"  | median {signed(rnd(statistics.median(f), 2), 2)} · {sum(x > 0 for x in f)}/{len(f)} ahead")
    seeds = [R(v, name_(p, LUMODA)).get("demand_seed") for p in ps]
    ek.append(("PATHS: the demand seeds differ", len(set(map(str, seeds))) == len(ps)))


# ---------------------------------------------------------------------------
# FORECAST ACCURACY
# ---------------------------------------------------------------------------


def accuracy_section(v, ek) -> None:
    print("The forecast sales in the arm's Monday log (from that Monday to the exit) against the positive sales realised in "
          "the arm's own run (mainline and online lane). WAPE = 100 × Σ|f − r| ÷ Σ r; bias = 100 × (Σ f − Σ r) ÷ Σ r; "
          "first = every option's first log row. Uniform writes no forecast.")
    rows = []
    for k in game.PATH0_ARMS:
        for z in SEASONS:
            i = R(v, name_(0, k, z))["accuracy"]
            rows.append([arm_label(k), z, pct(i["wape"]), pct(i["bias"]), pct(i["wape_first"]), s(i["rows"])])
    _table(["arm", "season", "WAPE", "bias", "WAPE (first)", "rows"], rows)


# ---------------------------------------------------------------------------
# SIDE EFFECTS
# ---------------------------------------------------------------------------


def side_effects_section(v, ek) -> None:
    print("Non-test options (the same run window: other seasons, the Outlet line, Basic, NOS) and substitution: arm − "
          "Lumoda. The returns of season sales after the exit fall into the outlet window (Ruling R18; total revenue is "
          "not affected).")
    for z in (*SEASONS, TOTAL):
        sub(SEASON_LABELS[z])
        rows = []
        for k in game.PATH0_ARMS:
            if z == TOTAL:
                M(v, k, TOTAL)
                se = v.game["totals"]["0"][k]["side_effects"]
            else:
                se = R(v, name_(0, k, z))["side_effects"]
            rows.append([arm_label(k), signed(rnd(mtry(se["revenue_gap_non_test"]), 2), 2)]
                        + [signed(rnd(mtry(se.get(f"revenue_gap_{x}", 0.0)), 2), 2)
                           for x in ("collection", "outlet", "basic", "nos")]
                        + [signed(se["substitute_received_gap"]), signed(se["substituted_gap"]),
                           signed(se["manual_transfer_gap"]), signed(se["manual_transfer_gap_test"])])
        _table(["arm", "non-test revenue (TRY m)", "Collection", "Outlet", "Basic", "NOS",
                "substitute sales received (units)", "substituted away", "manual transfer", "manual transfer (test)"], rows)
    lu = R(v, name_(0, "opt", "SS25"))["side_effects"]["revenue_non_test_lumoda"]
    print(f"  scale: Lumoda's non-test revenue (the SS25 run window) {s(mtry(lu), 2)} TRY m")


# ---------------------------------------------------------------------------
# STORY
# ---------------------------------------------------------------------------


def _series_table(t: dict) -> None:
    _table(["week", "launch week", "sales", "rate", "outlet rate", "stores", "outlet stores", "DC"],
           [[wk(r["week"]), str(r["launch_week"]), s(r["sales"]), pct_of(r["rate"], 0) if r["rate"] is not None else "—",
             pct_of(r["outlet_rate"], 0) if r["outlet_rate"] is not None else "—", s(r["store_stock"]),
             s(r["outlet_stock"]), s(r["dc"])] for r in t["weekly"]])


def _spread(label: str, d: dict) -> None:
    print(f"  {label}: in stores {s(d['store'])} units ({s(d['store_count'])} stores), in the DC {s(d['dc'])}, total "
          f"{s(d['store'] + d['dc'])}; Istanbul {s(d['istanbul'])} (Ali), Anatolia {s(d['anatolia'])} (Veli)")
    print("    the largest stores by stock: " + " · ".join(
        f"{m['name']} ({m['city']}) {s(m['units'])}" for m in d["largest"]))


def _jumpsuit_section(h: dict, role: str) -> None:
    t = h["jumpsuits"][role]
    decision = next((r for r in t["weekly"] if r["week_start"] == t["decision_day"]), None)
    sub(f"{t['option_id']} {t['model_name']} ({t['colour']}), wave {s(t['wave'])}, list price TRY {s(t['list_price'], 2)}, "
        f"cost TRY {s(t['cost_price'], 2)}")
    rpt = ", ".join(f"{s(r['units'])} units (delivered {day_text(r['delivered_to_markdown_days'])})" for r in t["rpt"]) or "none"
    print(f"  supply {s(t['supply'])} units (initial {s(t['supply_initial'])}, RPT {s(t['supply_rpt'])}: {rpt}); sales up to "
          f"the markdown start {s(t['sales_before'])} units, markdown-start STR {pct(t['str_markdown'])}")
    if decision is not None:
        before = [r["sales"] for r in t["weekly"] if decision["week"] - 4 <= r["week"] < decision["week"]]
        print(f"  decision day (launch week {s(decision['launch_week'])}, {week_text(decision['week'])}): on hand "
              f"{s(decision['store_stock'] + decision['dc'])} units (stores {s(decision['store_stock'])}, DC "
              f"{s(decision['dc'])}); sales in the week before the decision day {s(before[-1]) if before else '—'}, the "
              f"mean of the previous {s(len(before))} weeks {s(sum(before) / len(before)) if before else '—'}; sales in the "
              f"decision week {s(decision['sales'])}")
    _spread("stock on the decision day", t["decision_stock"])
    _spread("stock on the markdown day", t["markdown_stock"])
    print(f"  left 7 days before the exit {s(t['exit_left']['store'] + t['exit_left']['dc'])} units (stores "
          f"{s(t['exit_left']['store'])}, DC {s(t['exit_left']['dc'])}); dead stock at exit + 120 {s(t['dead_stock'])} units "
          f"({pct_of(t['dead_stock'] / t['supply'] if t['supply'] else None)} of the supply)")
    lu = t["lumoda"]
    four = [r for r in t["weekly"] if -4 <= r["week"] <= 0]
    print(f"  Lumoda: first week with a rate {week_text(lu['first_markdown_week'])}, deepest {pct_of(lu['deepest'], 0)}; the "
          "rate from 4 weeks before the markdown to the markdown week " + " · ".join(
              f"{wk(r['week'])}: {pct_of(r['rate'] or 0, 0)}" for r in four))
    print("  the weekly series (weeks relative to the markdown week; stores, outlet stores and DC the Monday snapshot):")
    _series_table(t)


def _path_text(path: list[dict]) -> str:
    """The weeks the rate changes: "−8: 30% · −4: 40%" ("no markdown" if never marked down)."""
    out, last = [], 0.0
    for r in path:
        if r["rate"] != last:
            out.append(f"{wk(r['week'])}: {pct_of(r['rate'], 0)}")
            last = r["rate"]
    return " · ".join(out) or "no markdown"


def story_section(v, ek) -> None:
    h = H(v)
    sc = h["scene"]
    print(f"  scene (spec §0/3): {h['season']}, two navy jumpsuits (many {sc['many']}, few {sc['few']}) and the Lumberjack "
          f"Shirt ({sc['shirt']}); from the published data (path 0 Lumoda)" + (" — SMALL fallback scene" if h["scene_fallback"] else ""))
    for role in ("many", "few"):
        _jumpsuit_section(h, role)
    g = h["shirt"]
    sub(f"{g['option_id']} {g['model_name']} ({g['colour']}): Lumoda's blind spot")
    rpt = g["rpt"][-1] if g["rpt"] else None
    print(f"  supply {s(g['supply'])} units (initial {s(g['supply_initial'])}, RPT {s(g['supply_rpt'])}); physical store "
          f"sales up to the markdown day {s(g['sales_before_physical'])}, sent to the stores {s(g['sent_to_stores'])}: "
          f"Lumoda's STR {s(g['str_lumoda'], 2)}; all sales {s(g['sales_before'])} ÷ supply: {s(g['str_supply'], 2)}")
    if rpt:
        print(f"  RPT {s(rpt['units'])} units: ordered {day_text(rpt['ordered_to_markdown_days'])}, delivered to the DC "
              f"{day_text(rpt['delivered_to_markdown_days'])}")
    print(f"  Lumoda: deepest {pct_of(g['lumoda']['deepest'], 0)}, first week with a rate "
          f"{week_text(g['lumoda']['first_markdown_week'])}; dead stock at exit + 120 {s(g['dead_stock'])} units (of "
          f"{s(g['supply'])} units)")
    sub("three options in every arm (path 0, SS25): the price path and the result")
    for role in ("many", "few", "shirt"):
        oid = sc[role]
        rows = []
        for arm in PATH0:
            if arm not in h["arms"]:
                rows.append([arm_label(arm), "missing"] + ["—"] * 7)
                continue
            r = h["arms"][arm]["options"][role]
            so = r["result"]
            rows.append([arm_label(arm), _path_text(r["price_path"]), s(so["sales_to_exit"]), s(so["exit_left_units"]),
                         s(so["dead_stock_units"]), s(mtry(so["total_revenue"]), 2), s(mtry(so["markdown_try"]), 2),
                         s(mtry(so["contribution"]), 2), pct_of(r["deepest"], 0)])
        print(f"  {oid}:")
        _table(["arm", "rate path (week: rate)", "sales to the exit", "left at exit", "dead stock", "total revenue (TRY m)",
                "markdown TRY", "contribution", "deepest"], rows)
    d = h["lesson"]
    print(f"  lesson (many): opt first marks down {week_text(d['many_opt_first_markdown_week'])}; Lumoda's rule starts "
          f"{week_text(d['lumoda_start_week'])} at the earliest: "
          + ("the lesson is seen at the decision moment (opt marks down before Lumoda)" if d["many_before_lumoda"]
             else "THE LESSON IS NOT SEEN AT THE DECISION MOMENT: opt does not mark this jumpsuit down before Lumoda's rule"))
    print("  lesson (few): opt " + (f"marks this jumpsuit down {week_text(d['few_opt_first_markdown_week'])}"
                                    if d["few_opt_marked_down"] else "never marks this jumpsuit down before the exit"))
    ml = h["monday_list"]
    for key_, label in (("decision_day", "the decision day"), ("markdown_day", "the markdown day")):
        p = ml[key_]
        sub(f"Monday list (opt log, {label}): {s(p['options'])} options decide, with a rate > 0 {s(p['marked_down'])} "
            "(" + " · ".join(f"{pct_of(float(x), 0)} {s(n)}" for x, n in p["rates"].items()) + ")")
        _table(["option", "rate", "forecast sales (to the exit)", "sellable stock", "expected leftover"],
               [[r["option_id"], pct_of(r["rate"], 0), s(r["forecast_sales"]), s(r["sellable"]), s(r["expected_left"])]
                for r in p["rows"]])
    lu_m, op_m = h["arms"][LUMODA]["options"]["many"]["result"], h["arms"]["opt"]["options"]["many"]["result"]
    op_f = h["arms"]["opt"]["options"]["few"]
    question(8, f"What happened to the two navy jumpsuits in every arm? {sc['many']}: dead stock under Lumoda "
                f"{s(lu_m['dead_stock_units'])}, under opt {s(op_m['dead_stock_units'])} units "
                f"({signed(diff(lu_m['dead_stock_units'], op_m['dead_stock_units']))}); opt first marks down "
                f"{week_text(d['many_opt_first_markdown_week'])} ("
                + ("before Lumoda: the lesson is seen at the decision moment" if d["many_before_lumoda"]
                   else "the lesson is not seen at the decision moment")
                + f"); {sc['few']}: opt " + (f"marks down {week_text(op_f['first_markdown_week'])}" if d["few_opt_marked_down"]
                                             else "never marks down")
                + f", left at exit {s(op_f['result']['exit_left_units'])} units")
    ek += [("STORY: path 0 Lumoda is game.json's", h["lumoda_key"] == R(v, LUMODA)["key"]),
           ("STORY: every path 0 arm was read", not h["missing_arms"]),
           ("STORY: the decision day equals source.decision_window's", h["decision_day_consistent"]),
           ("STORY: the measure code is today's", h["measure_code"] == v.measure_code)]
    for arm, r in h["arms"].items():
        name = name_(0, arm, h["season"])
        ek.append((f"STORY: the {arm} run is game.json's", r["key"] == R(v, name)["key"]))
    for role in ("many", "few"):
        tt, lk = h["jumpsuits"][role], h["arms"][LUMODA]["options"][role]["result"]
        ek.append((f"STORY {role}: the published supply, leftover and dead stock = path 0 Lumoda's option table (a "
                   "dirty-record allowance in store stock)", tt["supply"] == lk["supply_units"]
                   and tt["dead_stock"] == lk["dead_stock_units"] and tt["exit_left"]["dc"] == lk["exit_left_dc_units"]
                   and within_dirty_allowance(tt["exit_left"]["store"], lk["exit_left_store_units"])))


# ---------------------------------------------------------------------------
# DEMO
# ---------------------------------------------------------------------------


def demo_section(v, ek) -> None:
    res = scenarios.results(v.game)
    print(f"  {len(res)} combinations: arm {{{', '.join(scenarios.ARMS)}}} × season {{{', '.join(scenarios.SEASONS)}}}; "
          "cards the contribution gap to Lumoda (TRY m), dead stock (thousand units), markdown TRY (TRY m), full-price "
          "STR, end STR (all one decimal: the two-decimal value rounded once)")
    labels = {p["name"]: p["value_labels"] for p in scenarios.PARAMETERS}
    _table(["combination", "contribution gap (TRY m)", "dead stock (thousands)", "markdown (TRY m)", "full-price STR",
            "end STR", "run"],
           [[f"{labels['arm'][a.split('|')[0]]} · {labels['season'][a.split('|')[1]]}",
             signed(r["summary"]["contribution_gap_mtry"], 1), s(r["summary"]["dead_stock_k"], 1),
             s(r["summary"]["markdown_mtry"], 1), pct(r["summary"]["fp_str"], 1), pct(r["summary"]["end_str"], 1),
             ", ".join(x["run"] for x in r["rows"])] for a, r in res.items()])
    ek.append(("DEMO: 18 combinations", len(res) == len(scenarios.ARMS) * len(scenarios.SEASONS)))
    for a, r in res.items():
        arm, sz = a.split("|")
        z = scenarios.SEASONS[sz] or TOTAL
        lu, o = M(v, LUMODA, z), M(v, arm, z)
        ek.append((f"DEMO {a}: contribution gap = report",
                   r["summary"]["contribution_gap_mtry"] == diff1(mtry(lu["contribution"]), mtry(o["contribution"]))))
    file = v.demo_file
    if file is None or file != scenarios.build(v.game):
        if not v.draft:
            raise AssertionError("DEMO: the site file is not equal to scenarios.build()")
        print("  [missing: the demo file is not current]")
    else:
        print(f"  site file {scenarios.TARGET.name}: version {file['version']} (a digest of the content)")
    if v.demo_bytes is not None or not v.draft:
        ek.append(("DEMO: the site file within budget", v.demo_bytes is not None and v.demo_bytes < scenarios.BUDGET))


def narrative_section(v, ek) -> None:
    print("Definitions put in for the narrative, not from the data (assumptions; not presented as exact numbers in the "
          "articles):")
    for key_, d in NARRATIVE_ASSUMPTIONS.items():
        print(f"  {key_}: {d}")


# ---------------------------------------------------------------------------
# CONSERVATION
# ---------------------------------------------------------------------------


def conservation_section(v, ek) -> None:
    count = 0
    for k in grid():
        if k.arm == LUMODA or k.name not in v.valid:
            continue
        e = R(v, k.name)
        kr = e.get("conservation") or {}
        ek.append((f"{k.name}: the contracts ({', '.join(CONSERVATION_FIELDS)})", e.get("valid") is True
                   and all(kr.get(a) is True for a in CONSERVATION_FIELDS)))
        count += 1
    ek.append(("every grid run valid and measured", v.draft or len(v.valid) == len(grid())))
    for p in current_paths(v):
        for arm in (LUMODA, *(game.PATH0_ARMS + game.ABLATION_ARMS if p == 0 else game.PATH_ARMS)):
            t = ((v.game.get("totals") or {}).get(str(p)) or {}).get(arm)
            ek.append((f"total path {p} {arm}: present and valid", t is not None and t.get("valid") is True))
    a = A(v)
    if v.scale == "full":
        ek.append(("path 0's learning from the published DuckDB",
                   v.game.get("paths", {}).get("0", {}).get("source") == game.PUBLISHED))
        ek.append(("DATA from the published DuckDB", a.get("source") == game.PUBLISHED))
    ek.append(("analysis.json from this game.json's path 0 Lumoda", a.get("lumoda_key") == R(v, LUMODA)["key"]))
    for k in grid():
        if k.name in v.valid:
            ek.append((f"{k.name}: measured with its path's Lumoda run",
                       R(v, k.name).get("lumoda_key")
                       == (v.game["runs"].get(game.run_name(k.path, LUMODA)) or {}).get("key")))
    n = conservation(ek)
    print(f"  {s(n)} checks held: the contracts of {s(count)} runs (RPT and initial allocation identical to Lumoda's, "
          "supply identical, ladder, no shallowing, window, calendar floor), the same supply in every arm, the path "
          "totals, path 0's learning and DATA from the published DuckDB,")
    print("  the decision-moment check (the opt and opt_trap logs), the test arms run with the value the calibration "
          "chose, the story and demo records, the data counts.")
    print("  every run measured with its path's Lumoda run; every cached run run with today's code, data and library "
          "versions (meta.json).")
    print(f"  game.json records with today's measure code ({v.measure_code[:12]}); analysis.json {a['code'][:12]}; "
          f"story.json {(v.story or {}).get('code', '—')[:12]}; calibration.json "
          f"{(v.calibration or {}).get('measure_code', '—')[:12]}.")


SECTIONS = [
    ("DATA", data_section), ("ELASTICITY", elasticity_section), ("CALIBRATION", calibration_section),
    ("PATH 0", path0_section), ("DECOMPOSITION", decomposition_section), ("QUARTILES", quartile_section),
    ("PATHS", paths_section), ("FORECAST ACCURACY", accuracy_section), ("SIDE EFFECTS", side_effects_section),
    ("STORY", story_section), ("DEMO", demo_section), ("NARRATIVE ASSUMPTIONS", narrative_section),
    ("CONSERVATION", conservation_section),
]


def body(v) -> None:
    """Every section in order; conservation last (AssertionError if it fails). In a draft a section raising
    `Missing` is skipped."""
    print("Markdown calendar — the v4 report. Source: output/game.json (python -m markdown_calendar.game), "
          f"output/calibration.json, output/analysis.json, output/story.json, site/src/data/scenarios/{scenarios.TARGET.name}.")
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
