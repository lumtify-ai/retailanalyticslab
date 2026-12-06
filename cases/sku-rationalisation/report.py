"""EVERY published number of the SKU rationalisation series (6 articles) is printed from here (v4).

    cd cases\\sku-rationalisation
    set PYTHONIOENCODING=utf-8
    ..\\..\\.venv\\Scripts\\python -m sku_rationalisation.game grid --block path0 --block paths --block depth --measure
    ..\\..\\.venv\\Scripts\\python analysis.py                    # output/analysis.json (no runs)
    ..\\..\\.venv\\Scripts\\python scenarios.py                   # output/story.json + the site's demo file (Task 9)
    ..\\..\\.venv\\Scripts\\python report.py > output\\report.txt
    ..\\..\\.venv\\Scripts\\python report.py --draft              # a format check with missing or old inputs
    ..\\..\\.venv\\Scripts\\python report.py --small              # output/small/ (development)

Under rule B (CLAUDE.md "Source of truth") the articles' numbers come from the Turkish edition's full run
(`cikti/rapor.txt`); this report is the same code in English and is shown equal to the Turkish one line by line
on the SMALL world (`tests/test_parity.py`).

Standing rule: a new number goes in here before it enters an article; the number check (`python
number_check.py`) checks that every number of the articles appears in the report. Numbers are printed in English
(comma thousands, point decimals, `12.34%`, `−0.32`). Made-up numbers are forbidden. The report prints no calendar
date and no year (the decision day is printed as days before the first launch); the seasons are printed with the
names the article will quote ("winter season", "summer season"), the season code only in square brackets, where
the article will not take it.

Sections (`SECTIONS`, in this order; plan Task 8, spec §4, §5, §8):

    DISCOVERY     per season the candidates, the plan units, the decision day, the history visible at the
                  decision day; MOQ and capacity (analysis.json)
    TRANSFER      the transfer-share estimate ↔ the true share, per subcategory (path 0) and a summary per path;
                  the chain share ↔ the truth's mean weighted by unmet demand; the placebo (analysis.json)
    CUTS          options cut per arm × season × path; the cut options' plan units and true demand
    HEADLINE      the arm − Lumoda contribution gap: per path (the gap of the two printed contributions), the path
                  median, on how many paths ahead; two seasons and the total. The headline number is the path
                  median, not path 0 (spec §8). A separate line for an arm that cut nothing (Ruling R13, R20):
                  the arm is Lumoda itself, the gap 0
    ORACLES       why the oracles cut almost nothing: the options with D > q, ΣD, Σq and their ratio, the lowest
                  net (R14, R20)
    DIAGNOSIS     the runs that cut: the cut options' demand, substituted, permanent loss, MOQ excess, leftover
                  cost, markdown TRY, availability, requested ↔ given extra initial buy (Ruling R3)
    DEPTH         `rule` at 5% / 10% / 20% (in the HEADLINE form; a decomposition)
    SCENE         the story's two options (the rule cuts, the model carries; one moves to a neighbour, one is
                  lost without a sibling cut; Ruling R24), per season the Collection demand ÷ plan base (ORACLES'
                  ΣD, Σq and the option median) and the candidate list; the pool is checked against the rule run's
                  diagnosis (`output/story.json`). The measured gap of the path 0 rule run only tests the option
                  calculation; the headline is HEADLINE's path median
    DEMO          the demo subcategory's arm × season cards (`demo_cards`; `scenarios.py` carries them to the
                  site file; Ruling R25)
    LIMITS        the measurement's assumptions (R16, R17, the model's known leanings, spec §8 out of scope); the
                  claim "the transfer estimate is low" only if the TRANSFER measurement holds, with its basis
                  (`transfer_basis`; otherwise `Missing`)
    CONSERVATION  the runs' contracts, the totals, freshness

The report is written to a buffer first; if conservation fails or an input is missing or old, not a single line
goes to stdout, the message goes to stderr, exit code 1 (`Missing`). Old means: a run of the grid
(`game.BLOCKS`) is not in game.json or game.json has a run not in the grid; a record not measured with today's
measure code, an arm's record not built with today's decision code or not with its path's current Lumoda run, the
decision record (`output/decisions/<name>.json`) not game.json's; the record's key not the key of today's code,
data and versions (`simulation.prepare`, without running); the run not in the cache; `valid` or a conservation
False; `stop` not empty; a path's record or transfer error missing; `analysis.json` not written with today's code
or not from this game.json's runs; `story.json` missing (Ruling R-PF3) or without `lumoda_key` or not path 0's
Lumoda run's (Ruling R21), not written with today's `story` code or a run it read with a key other than
game.json's. In the final mode also `Missing`: at FULL scale the candidates are not 210; a run that cut has no
`increase`; the printed "ahead" count differs from the one counted from the raw gaps (a gap rounds to 0.00); a
field is missing in a section (KeyError/TypeError).
`--draft` uses the old records, passes the sections resting on a missing input as "[missing: …]" and lists them
at the end (exit code 2; this output cannot be a source for the articles: the `DRAFT` mark, the number check
rejects it); `--small` reads the SMALL scale's outputs (always a draft).

Every gap and ratio printed is computed from the printed operands (`rnd`, `diff`, `ratio`); every one-decimal
gap is the two-decimal gap rounded once (`diff1`). The total's path gap is the sum of the two printed season
gaps. Money is in TRY m (two decimals; beside a gap, in brackets, one decimal), valuation nets in TRY, shares
three decimals, percentages two decimals, units whole. This file reads no data and runs no simulation; the
definitions are in the notes of `sku_rationalisation/metrics.py` and `analysis.py`.
"""

import argparse
import contextlib
import functools
import io
import json
import math
import re
import statistics
import sys
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from sku_rationalisation import constants, game, ordering, simulation, source
from sku_rationalisation import story as story_module

import analysis

ROOT = Path(__file__).resolve().parent
SEASONS = constants.GAME_SEASONS
TOTAL = "total"
SEASON_NAMES = {"AW24": "winter season", "SS25": "summer season", TOTAL: "both seasons"}
LUMODA = game.LUMODA
PATHS = constants.PATHS
ARMS = ("model", "rule", "oracle_demand", "oracle_share")          # HEADLINE order: spec §5's headline first
DEPTH_LABELS = {f"rule_d{round(100 * d):02d}": d for d in game.EXTRA_DEPTHS}
DEPTHS = tuple(sorted({**DEPTH_LABELS, "rule": constants.RULE_DEPTH}.items(), key=lambda x: x[1]))
ARM_NAMES = {LUMODA: "Lumoda", "rule": "rule", "model": "model", "oracle_demand": "oracle_demand",
              "oracle_share": "oracle_share", **{e: f"rule {round(100 * d)}%" for e, d in DEPTH_LABELS.items()}}
CONSERVATION_FIELDS = ("cut_empty", "cut_not_marked_down", "contribution_parts_sum", "demand_balance",
                       "other_season_buys_same", "kept_buys_not_lower", "leftover_balance")
DRAFT_MARK = "DRAFT"
# Scope (spec §2): 210 Collection options per season are candidates (tests/test_source.py::test_candidates_210);
# at FULL scale the candidate count of DISCOVERY and of every valuation is checked against it.
CANDIDATE_COUNT = 210
_TOL = 1e-6


class Missing(Exception):
    """An input the report rests on is missing or old (stderr, exit 1; in a draft the section is skipped)."""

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


def mtry_text(x2: float) -> str:
    """A two-decimal TRY m gap and its one-decimal rounding: "−7.69 TRY m (−7.7)"."""
    return f"{signed(x2, 2)} TRY m ({signed(one_decimal(x2), 1)})"


def heading(text: str) -> None:
    print(f"\n=== {text} ===")


def sub(text: str) -> None:
    print(f"\n--- {text} ---")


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


def _close(a, b, tol: float = _TOL) -> bool:
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))


# ---------------------------------------------------------------------------
# The grid and freshness
# ---------------------------------------------------------------------------


def grid() -> list:
    """Every run the report expects: `game.BLOCKS` (path 0, paths, depth; 65)."""
    return list(dict.fromkeys(k for b in game.BLOCKS for k in game.grid(b)))


def spec_for(path: int, label: str, season: str | None = None) -> game.RunSpec:
    if label == LUMODA:
        return game.RunSpec(int(path), None, LUMODA)
    if label in DEPTH_LABELS:
        return game.RunSpec(int(path), season, "rule", DEPTH_LABELS[label])
    return game.RunSpec(int(path), season, label)


def lumoda_name(path: int) -> str:
    return spec_for(path, LUMODA).name


@functools.cache
def _lumoda_key(path: int, scale: str) -> str:
    return simulation.prepare(lumoda_name(path), path=path, multipliers=None, parameters={}, scale=scale).key


def expected_key(spec: game.RunSpec, multipliers: dict | None, scale: str = "full") -> str:
    """The run key of today's code, data and versions (`simulation.prepare`, without running; `game.GamePath.prepared`):
    an arm that cuts nothing (empty multipliers) is its path's Lumoda run."""
    if spec.arm == LUMODA or not multipliers:
        return _lumoda_key(spec.path, scale)
    return simulation.prepare(spec.name, path=spec.path, multipliers=multipliers, parameters={"season": spec.season},
                              scale=scale).key


def _json(path: Path) -> dict | None:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _conservation_text(c: dict) -> list[str]:
    return sorted(a for a in CONSERVATION_FIELDS if c.get(a) is not True)


def valid_runs(o: dict, *, measure_code: str, decision_code: str, cache: Path, decisions: Path,
               key) -> tuple[set, set, list]:
    """(valid names, names measured in game.json, problems). Valid: every freshness condition of the module note.
    `key(spec, multipliers)`: the expected run key (`expected_key`; the tests give it)."""
    runs = o.get("runs", {})
    expected = {k.name for k in grid()}
    problems = [f"game.json: {name} is not in today's grid (an old run record)"
                for name in ordering.sort_values(set(runs) - expected, "run")]
    valid, present = set(), set()
    for k in grid():
        e = runs.get(k.name)
        if e is None:
            problems.append(f"game.json: no {k.name} (python -m sku_rationalisation.game grid … --measure)")
            continue
        present.add(k.name)
        lum = runs.get(lumoda_name(k.path)) or {}
        pr = []
        if e.get("measure_code") != measure_code:
            pr.append("not measured with today's measure code")
        if k.arm == LUMODA:
            if e.get("key") != key(k, None):
                pr.append("its key is not the key of today's code, data and versions")
            sz = e.get("seasons") or {}
            conservations = {z: (sz.get(z) or {}).get("conservation") or {} for z in SEASONS}
        else:
            if e.get("decision_code") != decision_code:
                pr.append("not built with today's decision code")
            if not lum.get("key") or e.get("lumoda_key") != lum.get("key"):
                pr.append(f"not measured with its path's current Lumoda run (lumoda_key ≠ {lumoda_name(k.path)})")
            decision = _json(Path(decisions) / f"{k.name}.json")
            if decision is None:
                pr.append("no decision record")
            elif decision.get("key") != e.get("key") or decision.get("decision_code") != e.get("decision_code"):
                pr.append("the decision record is not game.json's")
            elif e.get("key") != key(k, decision.get("multipliers") or {}):
                pr.append("its key is not the key of today's code, data and versions")
            if e.get("valid") is not True:
                pr.append("not valid (valid False)")
            conservations = {e.get("season"): e.get("conservation") or {}}
        for z, c in conservations.items():
            if _conservation_text(c):
                pr.append(f"conservation failed ({z}): {', '.join(_conservation_text(c))}")
        a = e.get("key") or ""
        folder = lumoda_name(k.path) if (k.arm != LUMODA and a == lum.get("key")) else k.name
        meta = _json(Path(cache) / f"{folder}_{a[:20]}" / "meta.json") or {}
        if not a or meta.get("key") != a:
            pr.append(f"its run is not in the cache ({folder}_{a[:20]})")
        if pr:
            problems.append(f"game.json: {k.name}: " + "; ".join(pr))
        else:
            valid.add(k.name)
    return valid, present, problems


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


@dataclass
class ReportData:
    game: dict
    analysis: dict | None
    story: dict | None
    scale: str = "full"
    draft: bool = False
    valid: set = field(default_factory=set)
    present: set = field(default_factory=set)
    missing: list = field(default_factory=list)
    measure_code: str = ""
    decision_code: str = ""


def prepare(*, small: bool = False, draft: bool = False, output: Path | None = None, cache: Path | None = None,
            measure_code: str | None = None, decision_code: str | None = None, analysis_code: str | None = None,
            story_code: str | None = None, key=None) -> ReportData:
    """Reads the inputs and checks their freshness (module note). In the final mode a missing or old input is
    `Missing`; in a draft it goes to `ReportData.missing`. `game.json` is needed in both. The tests give the codes
    and `key`."""
    scale = "small" if small else "full"
    output = analysis.output_dir(scale) if output is None else Path(output)
    cache = simulation.RUN_DIR if cache is None else Path(cache)
    mcode = game.measure_code() if measure_code is None else measure_code
    dcode = game.decision_code() if decision_code is None else decision_code
    key = (lambda spec, c: expected_key(spec, c, scale)) if key is None else key
    o = _json(output / "game.json")
    if o is None:
        raise Missing(f"no {output / 'game.json'}: first python -m sku_rationalisation.game grid … --measure")
    problems = []
    if o.get("scale") != scale:
        problems.append(f"game.json at the {o.get('scale')} scale (expected {scale})")
    valid, present, more = valid_runs(o, measure_code=mcode, decision_code=dcode, cache=cache,
                                      decisions=output / "decisions", key=key)
    problems += more
    if o.get("stop"):
        problems.append("game.json stop (Ruling R19/R20): " + "; ".join(o["stop"]))
    runs = o.get("runs", {})
    for p in PATHS:
        y = (o.get("paths") or {}).get(str(p))
        lum = (runs.get(lumoda_name(p)) or {}).get("key")
        if y is None:
            problems.append(f"no game.json paths[{p}]")
            continue
        if y.get("lumoda_key") != lum:
            problems.append(f"game.json paths[{p}] not from the path's current Lumoda run")
        missing_s = [z for z in SEASONS if not (y.get("transfer_error") or {}).get(z)]
        if missing_s:
            problems.append(f"game.json paths[{p}] has no transfer error: {', '.join(missing_s)}")
    a = _json(output / "analysis.json")
    if a is None:
        problems.append("no analysis.json (python analysis.py)")
    else:
        if a.get("code") != (analysis.code_digest() if analysis_code is None else analysis_code):
            problems.append("analysis.json not written with today's code (python analysis.py)")
        if a.get("scale") != scale:
            problems.append(f"analysis.json at the {a.get('scale')} scale")
        for p in PATHS:
            lum = (runs.get(lumoda_name(p)) or {}).get("key")
            if lum is None or (a.get("lumoda_key") or {}).get(str(p)) != lum:
                problems.append(f"analysis.json path {p} not from this game.json's Lumoda run (python analysis.py)")
        for name, k in (a.get("decision_key") or {}).items():
            if (runs.get(name) or {}).get("key") != k:
                problems.append(f"analysis.json {name} not from this game.json's run (python analysis.py)")
    h = _json(output / "story.json")
    if h is None:
        problems.append("no story.json (Ruling R-PF3: SCENE and DEMO in Task 9)")
    elif not h.get("lumoda_key"):
        problems.append("story.json has no lumoda_key (Ruling R21)")
    elif h["lumoda_key"] != (runs.get(lumoda_name(0)) or {}).get("key"):
        problems.append("story.json not from this game.json's path 0 Lumoda run (Ruling R21)")
    else:
        if h.get("code") != (story_module.code_digest() if story_code is None else story_code):
            problems.append("story.json not written with today's code (python -m sku_rationalisation.story)")
        if not h.get("run_keys"):
            problems.append("story.json has no run_keys")
        for name, k in (h.get("run_keys") or {}).items():
            if (runs.get(name) or {}).get("key") != k:
                problems.append(f"story.json {name} not from this game.json's run (python -m sku_rationalisation.story)")
    if small:
        problems.append("SMALL scale: development output")
    if problems and not (draft or small):
        raise Missing(*problems)
    return ReportData(game=o, analysis=a, story=h, scale=scale, draft=draft or small, valid=valid, present=present,
                      missing=problems, measure_code=mcode, decision_code=dcode)


# ---------------------------------------------------------------------------
# Shortcuts
# ---------------------------------------------------------------------------


def K(v: ReportData, name: str) -> dict:
    """A valid run's record (in a draft also a measured but old record); otherwise `Missing`."""
    if name in v.valid or (v.draft and name in v.present):
        return v.game["runs"][name]
    raise Missing(f"run {name}")


def R(v: ReportData, path: int, label: str, season: str) -> dict:
    return K(v, spec_for(path, label, season).name)


def contribution(v: ReportData, path: int, label: str, season: str) -> float:
    """The run's season contribution (TRY)."""
    if label == LUMODA:
        return K(v, lumoda_name(path))["seasons"][season]["contribution"]["contribution"]
    return R(v, path, label, season)["contribution"]["contribution"]


def A(v: ReportData) -> dict:
    if v.analysis is None:
        raise Missing("analysis.json")
    return v.analysis


def AK(v: ReportData, *path: str) -> dict | None:
    """A part of analysis.json. If missing, `Missing` in the final mode; None in a draft (the section passes that
    line as "[missing: …]", the lines independent of the analysis are printed)."""
    x = v.analysis
    for a in path:
        x = (x or {}).get(a)
    if x is None and not v.draft:
        raise Missing("analysis.json " + " ".join(path))
    return x


def H(v: ReportData) -> dict:
    if v.story is None:
        raise Missing("story.json (Ruling R-PF3; Task 9)")
    return v.story


def arm_name(label: str) -> str:
    return ARM_NAMES.get(label, label)


def current_paths(v: ReportData, labels) -> list[int]:
    """The paths whose two seasons of these labels and whose Lumoda can be read."""
    out = []
    for p in PATHS:
        names = [lumoda_name(p)] + [spec_for(p, e, z).name for e in labels for z in SEASONS]
        if all(a in v.valid or (v.draft and a in v.present) for a in names):
            out.append(p)
    return out


def _paths_text(ps: list[int]) -> str:
    missing = [p for p in PATHS if p not in ps]
    return " · ".join(map(str, ps)) + (f"; missing paths: {', '.join(map(str, missing))}" if missing else "")


def _candidates(v: ReportData, path: int, season: str) -> int:
    return int(R(v, path, "model", season)["value_summary"]["n"])


# ---------------------------------------------------------------------------
# DISCOVERY
# ---------------------------------------------------------------------------


def discovery_section(v: ReportData, ek: list) -> None:
    a = A(v)
    kz = a.get("discovery")
    if not kz:
        raise Missing("analysis.json discovery")  # DISCOVERY comes wholly from the analysis
    print(f"  source: {'the published v4 DuckDB (the data the analyst sees)' if a.get('source') == 'published' else a.get('source')}"
          "; scope: the game season's Collection options (Outlet line, Basic and NOS are not cut, they can take "
          "substitute sales).")
    print("  plan units = Lumoda's initial order units (spec §4); decision day = the day the season's first initial "
          "order is placed; the arms see every row before that day.")
    for z in SEASONS:
        k = kz.get(z)
        if k is None:
            raise Missing(f"analysis.json discovery {z}")
        sub(f"{SEASON_NAMES[z]} [{z}]")
        print(f"  candidates: {s(k['candidates'])} Collection options; plan units total {s(k['plan_total'])}, smallest "
              f"{s(k['plan_min'])}, largest {s(k['plan_max'])}; mean per option "
              f"{s(ratio(k['plan_total'], k['candidates']), 0)}")
        print(f"  decision day: {s(k['decision_launch_days'])} days before the first launch")
        sz = " · ".join(f"{q} {s(d['options'])} (closed {s(d['closed'])})" for q, d in k["history_seasons"].items())
        print(f"  history visible at the decision day: {s(k['history_options'])} Collection options, closed "
              f"{s(k['history_closed'])}, open {s(k['history_open'])} [{sz}]")
        print(f"  the model's demand uncertainty (realised ÷ plan, R = sales ÷ plan): closed with a known plan "
              f"{s(k['history_planned_closed'])} options; across the chain mean min(R, 1) {s(k['ratio_sales'], 3)}, "
              f"mean R {s(k['ratio_demand'], 3)}")
        print(f"  options the MOQ binds {s(k['moq_options'])}; options the capacity clipped {s(k['capacity_clipped'])}; "
              f"suppliers with a use ≥ {s(100 * analysis.FULL_THRESHOLD)}% {s(k['full_suppliers'])}/"
              f"{s(k['suppliers'])}, their options {s(k['full_options'])}/{s(k['candidates'])}; the fullest supplier's "
              f"use {pct(100 * k['fullest'], 2)}")
        ek.append((f"DISCOVERY {z}: Lumoda world's initial buy equals the analysis's", k.get("initial_buy_same") is True))
        ek.append((f"DISCOVERY {z}: history option counts add up",
                   k["history_options"] == k["history_closed"] + k["history_open"]
                   and sum(d["options"] for d in k["history_seasons"].values()) == k["history_options"]))
        with contextlib.suppress(Missing):
            ek.append((f"DISCOVERY {z}: the candidates equal the model's valuation's",
                       _candidates(v, 0, z) == k["candidates"]))
        if v.scale == "full":
            ek.append((f"DISCOVERY {z}: the candidates are the {CANDIDATE_COUNT} in scope",
                       k["candidates"] == CANDIDATE_COUNT))


# ---------------------------------------------------------------------------
# TRANSFER
# ---------------------------------------------------------------------------


def _error(v: ReportData, path: int, z: str) -> list[dict]:
    h = (((v.game.get("paths") or {}).get(str(path)) or {}).get("transfer_error") or {}).get(z)
    if not h:
        raise Missing(f"game.json paths[{path}] transfer_error {z}")
    return h


def _error_summary(h: list[dict]) -> tuple[int, int, float]:
    """(the estimate below the truth, subcategories, the mean absolute value of the printed gaps)."""
    fk = [diff(r["truth"], r["estimate"], 3) for r in h]
    return sum(f < 0 for f in fk), len(fk), rnd(sum(abs(f) for f in fk) / len(fk), 3)


def transfer_section(v: ReportData, ek: list) -> None:
    print(f"The transfer-share estimate (demand_transfer.transfer_share: the stockout events of the "
          f"{s(source.HISTORY_DAYS)} days before the decision day, difference in differences) ↔ the engine's true "
          "substitution share (hidden). gap = estimate − truth, from the printed three-decimal values; source "
          f"subcategory (≥ {s(constants.TRANSFER_MIN_EVENTS)} events) or chain (the pool of every event). The model "
          "uses this share; oracle_share the truth.")
    for z in SEASONS:
        h = _error(v, 0, z)
        sub(f"{SEASON_NAMES[z]} [{z}], path 0 (the published data)")
        _table(["subcategory", "estimate", "truth", "gap", "source"],
               [[r["subcategory"], s(r["estimate"], 3), s(r["truth"], 3), signed(diff(r["truth"], r["estimate"], 3), 3),
                 r["source"]] for r in h])
        below, n, mae = _error_summary(h)
        print(f"  the estimate below the truth: {s(below)}/{s(n)} subcategories; mean absolute gap {s(mae, 3)}")
        ek.append((f"TRANSFER {z}: gap = estimate − truth",
                   all(_close(r["error"], r["estimate"] - r["truth"], 1e-9) for r in h)))
        g = AK(v, "transfer", z)
        if g is None:
            print(f"  [missing: analysis.json transfer {z}]")
            continue
        print(f"  chain share (the pool of every event, {s(g['event_count'])} events) {s(g['chain'], 3)}; the true "
              f"share's mean weighted by unmet demand {s(g['truth'], 3)}; the estimate's mean with the same weight "
              f"{s(g['estimate'], 3)} (gap {signed(diff(g['truth'], g['estimate'], 3), 3)})")
        print(f"  chain share ÷ the truth's weighted mean {s(ratio(g['chain'], g['truth'], 3, 3), 2)}")
        print(f"  placebo ({s(g['placebo_windows'])} windows in which A stayed in stock; its true value 0): "
              f"{signed(g['placebo'], 3)}")
        zr = [r["estimate"] for r in h if r["source"] == "chain"]
        ek.append((f"TRANSFER {z}: the share of the chain-sourced subcategories is the analysis's chain share",
                   all(_close(x, g["chain"], 1e-9) for x in zr)))
    sub("per path (every path learns from the published form of its own Lumoda world)")
    rows = []
    for p in PATHS:
        cells = [str(p)]
        for z in SEASONS:
            try:
                below, n, mae = _error_summary(_error(v, p, z))
                cells += [f"{s(below)}/{s(n)}", s(mae, 3)]
            except Missing:
                cells += ["—", "—"]
        rows.append(cells)
    _table(["path"] + [f"{SEASON_NAMES[z]}: {b}" for z in SEASONS for b in ("below", "mean abs. gap")], rows)
    holds, basis = transfer_basis(v)
    print(f"  is the estimate low (the basis of LIMITS): {'yes' if holds else 'NO'}; {basis}")
    ek.append(("TRANSFER: the estimate below the truth on every path and season (the LIMITS claim)", holds or v.draft))
    if not (holds or v.draft):
        raise Missing(f"TRANSFER: the LIMITS claim 'the estimate is low' does not hold in the measurement ({basis})")


def transfer_basis(v: ReportData) -> tuple[bool, str]:
    """The measurement of the LIMITS claim "the transfer estimate is low": (does it hold, the printed basis). It
    holds if on every path and season the estimate is below the truth in more than half of the subcategories
    (from the printed gaps) and, if there is an analysis, both the estimate's and the chain share's means weighted
    by unmet demand are below the truth's (path 0). The numbers in TRANSFER's rounding."""
    holds, parts = True, []
    for z in SEASONS:
        oz = {}
        for p in PATHS:
            with contextlib.suppress(Missing):
                oz[p] = _error_summary(_error(v, p, z))
        if not oz:
            raise Missing(f"game.json transfer_error {z}")
        holds = holds and all(below > n / 2 for below, n, _ in oz.values())
        p_low = min(oz, key=lambda p: (oz[p][0] / oz[p][1], p))
        below, n, _ = oz[p_low]
        text = (f"{SEASON_NAMES[z]}: the lowest of the {s(len(oz))} measured paths is path {p_low}, the estimate "
                f"below the truth in {s(below)} of {s(n)} subcategories")
        g = AK(v, "transfer", z)
        if g is not None:
            kg, zg, gg = rnd(g["estimate"], 3), rnd(g["chain"], 3), rnd(g["truth"], 3)
            holds = holds and kg < gg and zg < gg
            text += (f"; on path 0 the weighted mean estimate {s(kg, 3)} and the chain share {s(zg, 3)}, the truth's "
                     f"weighted mean {s(gg, 3)}")
        parts.append(text)
    return holds, "; ".join(parts)


# ---------------------------------------------------------------------------
# CUTS
# ---------------------------------------------------------------------------


def cuts_section(v: ReportData, ek: list) -> None:
    print("Options cut (arm × season × path). A cut option stays in the range and receives no goods (spec §2). Plan "
          "units = Lumoda's initial order units; true demand = the window demand in Lumoda's world (met + unmet).")
    ps = current_paths(v, ARMS)
    if not ps:
        raise Missing("the arm runs")
    print(f"  paths: {_paths_text(ps)}")
    rows = []
    for e in ARMS:
        for z in SEASONS:
            rows.append([arm_name(e), SEASON_NAMES[z]] + [s(R(v, p, e, z)["cut_count"]) for p in ps])
    _table(["arm", "season"] + [f"path {p}" for p in ps], rows)
    sub("the cut options' plan units and true demand (per path; demand ÷ plan from the printed values)")
    for e in ARMS:
        for z in SEASONS:
            rs = [(p, R(v, p, e, z)) for p in ps]
            if not any(r["cut_count"] for _, r in rs):
                continue
            parts = []
            for p, r in rs:
                t = r["diagnosis"]
                if not r["cut_count"]:
                    parts.append(f"path {p}: no cut")
                    continue
                parts.append(f"path {p}: {s(r['cut_count'])} options, plan {s(t['cut_plan_units'])}, true demand "
                             f"{s(t['cut_true_demand_lumoda'])} (÷ plan "
                             f"{s(ratio(t['cut_true_demand_lumoda'], t['cut_plan_units']), 2)})")
                ek.append((f"CUTS {r['name']}: cut count = list = diagnosis",
                           r["cut_count"] == len(r["cut"]) == t["cut_count"]))
            print(f"  {arm_name(e)} · {SEASON_NAMES[z]}: " + " · ".join(parts))


# ---------------------------------------------------------------------------
# HEADLINE (and DEPTH)
# ---------------------------------------------------------------------------


def gap_series(v: ReportData, label: str, season: str, ps: list[int]) -> list[tuple[int, float, float, float]]:
    """Per path (path, Lumoda contribution, arm contribution, gap): TRY m, two decimals, from the printed levels."""
    out = []
    for p in ps:
        lu, ko = rnd(mtry(contribution(v, p, LUMODA, season)), 2), rnd(mtry(contribution(v, p, label, season)), 2)
        out.append((p, lu, ko, diff(lu, ko, 2)))
    return out


def _cost_check(v: ReportData, label: str, z: str, ps: list[int], med: float, ek: list, tol: float,
                prefix: str = "HEADLINE") -> None:
    b = ((v.game.get("cost") or {}).get(label) or {}).get(z)
    if b is None:
        ek.append((f"{prefix} {label} {z}: game.json has a cost record", v.draft))
        return
    fk = {int(p): x for p, x in b["gaps"].items()}
    if z != TOTAL:
        ek.append((f"{prefix} {label} {z}: the cost gaps = the runs' contribution_gap",
                   all(_close(fk.get(p), R(v, p, label, z)["contribution_gap"]) for p in ps)))
    else:
        ek.append((f"{prefix} {label} {z}: the cost total's gaps = the sum of the two seasons' gaps",
                   all(_close(fk.get(p), sum(R(v, p, label, x)["contribution_gap"] for x in SEASONS)) for p in ps)))
    if sorted(fk) == sorted(ps):
        raw = list(fk.values())
        ek.append((f"{prefix} {label} {z}: the cost median and paths ahead from the gaps",
                   _close(b["median"], statistics.median(raw)) and b["paths_ahead"] == sum(x > 0 for x in raw)
                   and b["paths"] == len(raw)))
        ek.append((f"{prefix} {label} {z}: the printed median is the cost median (within the rounding)",
                   abs(med - mtry(b["median"])) <= tol))


def headline_block(v: ReportData, label: str, ps: list[int], ek: list, prefix: str = "HEADLINE") -> None:
    """`label` − Lumoda: the per-path lines, the path median and the paths-ahead line for the seasons and the total."""
    series = {}
    for z in SEASONS:
        series[z] = gap_series(v, label, z, ps)
        for p, lu, ko, f in series[z]:
            r = R(v, p, label, z)
            ek.append((f"{prefix} {r['name']}: contribution_gap = arm − Lumoda contribution",
                       _close(r["contribution_gap"], contribution(v, p, label, z) - contribution(v, p, LUMODA, z))))
    for z in (*SEASONS, TOTAL):
        if z == TOTAL:
            fs = [(p, rnd(series[SEASONS[0]][i][3] + series[SEASONS[1]][i][3], 2)) for i, p in enumerate(ps)]
            for i, (p, f) in enumerate(fs):
                print(f"    path {p}: {SEASON_NAMES[SEASONS[0]]} {signed(series[SEASONS[0]][i][3], 2)} + "
                      f"{SEASON_NAMES[SEASONS[1]]} {signed(series[SEASONS[1]][i][3], 2)} = {mtry_text(f)}")
        else:
            fs = [(p, f) for p, _, _, f in series[z]]
            for p, lu, ko, f in series[z]:
                print(f"    path {p}: Lumoda {s(lu, 2)} · {arm_name(label)} {s(ko, 2)} → {mtry_text(f)}")
        values = [f for _, f in fs]
        med = rnd(statistics.median(values), 2)
        ahead = sum(f > 0 for f in values)
        raw = [sum(R(v, p, label, x)["contribution_gap"] for x in (SEASONS if z == TOTAL else (z,))) for p in ps]
        if ahead != sum(x > 0 for x in raw):
            reason = (f"{prefix} {arm_name(label)} {z}: the printed paths ahead {ahead} ≠ {sum(x > 0 for x in raw)} "
                      "from the raw gaps (a path's gap rounds to 0.00 TRY m; more decimals are needed)")
            if not v.draft:
                raise Missing(reason)
            print(f"  [warning: {reason}]")
        print(f"  {prefix} · {arm_name(label)} − Lumoda · {SEASON_NAMES[z]}: path median {mtry_text(med)}; "
              f"ahead on {s(ahead)}/{s(len(values))} paths")
        _cost_check(v, label, z, ps, med, ek, 0.0101 if z != TOTAL else 0.0201, prefix)


def non_cutting_arm(v: ReportData, label: str, ps: list[int]) -> bool:
    """Did the arm cut nothing on every path and in both seasons, with Lumoda's run (Ruling R13, R20)."""
    return all(R(v, p, label, z)["cut_count"] == 0 and R(v, p, label, z)["same_as_lumoda"] is True
               and R(v, p, label, z)["key"] == K(v, lumoda_name(p))["key"] for p in ps for z in SEASONS)


def headline_section(v: ReportData, ek: list) -> None:
    print("Measure: the chain contribution in the season + outlet transfer window (spec §5): Σ every option (sales "
          "revenue − units sold × cost) − Σ the game season's Collection options (units left at the window's end × "
          "cost). Gap = arm − the same path's Lumoda, TRY m, from the printed two-decimal contributions; the headline "
          "number is the path median (not path 0), ahead = gap > 0.")
    ps = current_paths(v, ARMS)
    if not ps:
        raise Missing("the arm runs")
    print(f"  paths: {_paths_text(ps)}")
    for e in ARMS:
        sub(f"{arm_name(e)} − Lumoda")
        if non_cutting_arm(v, e, ps):
            n = sorted({_candidates(v, p, z) for p in ps for z in SEASONS})
            print(f"  HEADLINE · on all {s(len(ps))} paths and in both seasons, of {'/'.join(s(x) for x in n)} options "
                  f"{arm_name(e)} cut 0: the arm is Lumoda itself (its run key is Lumoda's), "
                  f"{arm_name(e)} − Lumoda = 0 by definition.")
        else:
            for z in SEASONS:
                print(f"  {arm_name(e)} · {SEASON_NAMES[z]}: options cut (path {' · '.join(map(str, ps))}) "
                      + " · ".join(s(R(v, p, e, z)["cut_count"]) for p in ps))
        headline_block(v, e, ps, ek)
        for p in ps:
            for z in SEASONS:
                r = R(v, p, e, z)
                if r["same_as_lumoda"]:
                    ek.append((f"HEADLINE {r['name']}: the same run as Lumoda → cut 0, gap 0, Lumoda's key",
                               r["cut_count"] == 0 and r["contribution_gap"] == 0.0
                               and r["key"] == K(v, lumoda_name(p))["key"]))


def depth_section(v: ReportData, ek: list) -> None:
    print("The depth sweep of `rule` (the bottom share by plan units): 5%, 10% (the headline's rule), 20%; in the "
          "HEADLINE form. For the rule only (a decomposition; spec §4).")
    labels = [e for e, _ in DEPTHS]
    ps = current_paths(v, labels)
    if not ps:
        raise Missing("the depth runs")
    print(f"  paths: {_paths_text(ps)}")
    for e, d in DEPTHS:
        sub(f"rule {s(100 * d, 0)}%")
        for z in SEASONS:
            print(f"  {SEASON_NAMES[z]}: options cut (path {' · '.join(map(str, ps))}) "
                  + " · ".join(s(R(v, p, e, z)["cut_count"]) for p in ps))
        headline_block(v, e, ps, ek, prefix="DEPTH")


# ---------------------------------------------------------------------------
# ORACLES
# ---------------------------------------------------------------------------


def oracles_section(v: ReportData, ek: list) -> None:
    print("The oracles separate the source of the gain: oracle_demand knows the option's true window demand (D), "
          "oracle_share the true substitution share. The gap of the two worlds (Ruling R14): net = m·S − a·(q − S) − "
          "p·m·S, S = expected sales. In the oracle S = min(D, q). If D ≥ q, S = q and net = m·q·(1 − p) > 0: only an "
          "option with D < q can be cut. D = the window demand in Lumoda's world (met + unmet, the outlet tail "
          "included); q = plan units.")
    ps = current_paths(v, ("model", "oracle_demand", "oracle_share"))
    if not ps:
        raise Missing("the model and oracle runs")
    print(f"  paths: {_paths_text(ps)}")
    for z in SEASONS:
        sub(f"{SEASON_NAMES[z]} [{z}]")
        rows, ratios, above, first = [], [], [], None
        for p in ps:
            k = AK(v, "oracles", str(p), z)
            kt, kp, md = R(v, p, "oracle_demand", z), R(v, p, "oracle_share", z), R(v, p, "model", z)
            if k is None:
                d_cols = ["—"] * 5
            else:
                td, tq = rnd(k["total_d"]), rnd(k["total_q"])          # the printed integers; the ratio from them
                r_ = rnd(ratio(td, tq), 2)
                ratios.append(r_)
                above.append(k["d_above_q"])
                first = (p, k, r_) if first is None else first
                d_cols = [f"{s(k['d_above_q'])}/{s(k['n'])}", s(k["d_below_q"]), s(td), s(tq), s(r_, 2)]
                kk = k.get("oracle_demand") or {}
                ek.append((f"ORACLES path {p} {z}: D < q for every cut option", kk.get("cut_d_below_q") is True))
                ek.append((f"ORACLES path {p} {z}: the analysis's valuation equals game.json's oracle_demand record",
                           kk.get("cut") == kt["cut_count"]
                           and _close(kk.get("net_min"), kt["value_summary"]["net_min"])))
                ek.append((f"ORACLES path {p} {z}: D > q + D < q ≤ n", k["d_above_q"] + k["d_below_q"] <= k["n"]))
                ek.append((f"ORACLES path {p} {z}: the candidates equal the model's valuation's",
                           k["n"] == md["value_summary"]["n"]))
            rows.append([str(p)] + d_cols + [
                s(kt["cut_count"]), s(kt["value_summary"]["net_min"]), s(kt["value_summary"]["net_negative"]),
                s(kp["cut_count"]), s(kp["value_summary"]["net_min"]), s(md["cut_count"]),
                s(md["value_summary"]["net_min"])])
        _table(["path", "D > q", "D < q", "ΣD", "Σq", "ΣD ÷ Σq", "oracle_demand cut", "lowest net (TRY)", "net < 0",
                "oracle_share cut", "lowest net (TRY)", "model cut", "lowest net (TRY)"], rows)
        if first is None:
            print(f"  [missing: analysis.json oracles {z}]")
        else:
            p0, k0, ratio0 = first
            b_med = statistics.median(above)
            print(f"  ORACLE · {SEASON_NAMES[z]}: options whose true demand exceeds the plan (D > q) on path {p0}: "
                  f"{s(k0['d_above_q'])}/{s(k0['n'])}, ΣD {s(rnd(k0['total_d']))} ÷ Σq {s(rnd(k0['total_q']))} = "
                  f"{s(ratio0, 2)}; path median {s(b_med, 0 if float(b_med).is_integer() else 1)}/"
                  f"{s(k0['n'])}, ΣD ÷ Σq {s(rnd(statistics.median(ratios), 2), 2)}")
        kt0 = R(v, ps[0], "oracle_demand", z)
        dk = ("—" if first is None or first[0] != ps[0]
              else s((first[1].get("oracle_demand") or {}).get("net_min_d_below_q")))
        print(f"  oracle_demand's lowest net, path {ps[0]}: {s(kt0['value_summary']['net_min'])} TRY "
              f"({s(kt0['value_summary']['net_negative'])} options with net < 0, {s(kt0['cut_count'])} options cut); "
              f"the lowest net of the options with D < q {dk} TRY")


# ---------------------------------------------------------------------------
# DIAGNOSIS
# ---------------------------------------------------------------------------


def _diagnosis_lines(v: ReportData, r: dict, path: int, z: str, ek: list) -> None:
    t = r["diagnosis"]
    lt = K(v, lumoda_name(path))["seasons"][z]["diagnosis"]
    demand = t["cut_true_demand"]
    print(f"  {arm_name(r['label'])} · {SEASON_NAMES[z]} · path {path}: {s(t['cut_count'])} options cut; plan units "
          f"{s(t['cut_plan_units'])}; their demand {s(t['cut_true_demand_lumoda'])} units in Lumoda's world, "
          f"{s(demand)} in the arm's world = substituted {s(t['substituted'])} + permanent loss "
          f"{s(t['permanent_loss'])} (substitution share "
          f"{pct(100 * ratio(t['substituted'], demand) if demand else None, 2)}); MOQ excess {s(t['moq_excess'])}")
    print(f"    end-of-season leftover cost {s(rnd(mtry(t['leftover_cost']), 2), 2)} TRY m (Lumoda "
          f"{s(rnd(mtry(lt['leftover_cost']), 2), 2)}; "
          f"{mtry_text(diff(mtry(lt['leftover_cost']), mtry(t['leftover_cost']), 2))}); markdown TRY "
          f"{s(rnd(mtry(t['markdown_try']), 2), 2)} TRY m (Lumoda {s(rnd(mtry(lt['markdown_try']), 2), 2)}; "
          f"{mtry_text(diff(mtry(lt['markdown_try']), mtry(t['markdown_try']), 2))})")
    print(f"    availability {pct(t['availability'])} (Lumoda {pct(lt['availability'])}; "
          f"{signed(diff(lt['availability'], t['availability'], 2), 2)} pts); in the options not cut "
          f"{pct(t['availability_kept'])}")
    ar = r.get("increase")
    if not ar:
        if not v.draft:
            raise Missing(f"game.json {r['name']} has no increase (Ruling R3)")
        ar = {}
    print(f"    extra initial buy (Ruling R3): for {s(ar.get('options_increased'))} options "
          f"{s(ar.get('requested_extra_units'))} units requested, {s(ar.get('given_extra_units'))} given; options the "
          f"capacity clipped {s(ar.get('options_clipped'))}")
    ek.append((f"DIAGNOSIS {r['name']}: the cut options' demand = substituted + permanent loss",
               demand == t["substituted"] + t["permanent_loss"]))
    if ar:
        ek.append((f"DIAGNOSIS {r['name']}: extra buy given ≤ requested",
                   ar["given_extra_units"] <= ar["requested_extra_units"]))
    ek.append((f"DIAGNOSIS {r['name']}: leftover cost = the contribution's leftover cost",
               _close(t["leftover_cost"], r["contribution"]["leftover_cost"])))


def diagnosis_section(v: ReportData, ek: list) -> None:
    print("The diagnosis of the runs that cut (not the headline; spec §5). The cut options' demand in the arm's "
          "world: no markdown is applied to a cut option (Ruling R16), its demand can be lower than in Lumoda's "
          "world. Substitution share = substituted ÷ demand. Availability: the share of cell-days with demand in the "
          "physical stores that have own sales.")
    ps = current_paths(v, ARMS)
    if not ps:
        raise Missing("the arm runs")
    for p in ps:
        rs = [(e, z, R(v, p, e, z)) for e in ARMS for z in SEASONS]
        cutting = [(e, z, r) for e, z, r in rs if r["cut_count"] > 0]
        sub(f"path {p}: {s(len(cutting))} runs that cut")
        for e, z, r in cutting:
            _diagnosis_lines(v, r, p, z, ek)
    sub("rule, per path (the cut options' demand in the arm's world)")
    rows = []
    for p in ps:
        for z in SEASONS:
            t = R(v, p, "rule", z)["diagnosis"]
            demand = t["cut_true_demand"]
            rows.append([str(p), SEASON_NAMES[z], s(demand), s(t["substituted"]), s(t["permanent_loss"]),
                         pct(100 * ratio(t["substituted"], demand) if demand else None, 2)])
    _table(["path", "season", "demand", "substituted", "permanent loss", "substitution share"], rows)


# ---------------------------------------------------------------------------
# SCENE, DEMO (Task 9 fills them), LIMITS
# ---------------------------------------------------------------------------


ROLE_NAMES = {"moved": "moved to a neighbour", "lost": "lost"}


def _rule_record(v: ReportData, z: str) -> tuple[dict, set, set]:
    """(the rule's record, the rule's cuts, the model's cuts), path 0."""
    r = R(v, 0, "rule", z)
    return r, set(r["cut"]), set(R(v, 0, "model", z)["cut"])


def _median_terms(pairs: list) -> list[tuple[int, int]]:
    """The terms of the demand ÷ plan median: of the pairs sorted by ratio the middle one (odd) or two (even)."""
    ordered = sorted(((int(d), int(p)) for d, p in pairs), key=lambda c: (c[0] / c[1], c))
    n = len(ordered)
    return ordered[n // 2: n // 2 + 1] if n % 2 else ordered[n // 2 - 1: n // 2 + 1]


def _collection(v: ReportData, z: str) -> dict:
    c = H(v)["candidates"][z].get("collection")
    if c is None:
        raise Missing(f"story.json candidates {z} collection")
    return c


def _base_median(c: dict) -> tuple[list, float]:
    """(the median's terms, the median as printed with two decimals)."""
    terms = _median_terms(c["pairs"])
    return terms, rnd(sum(d / p for d, p in terms) / len(terms), 2)


def _base_section(v: ReportData, z: str, ek: list) -> float:
    """The season's Collection base (story.collection_base): the totals, the ratio and the median from the printed
    terms; returns the median (two decimals, as printed)."""
    c = _collection(v, z)
    pairs = c["pairs"]
    terms, med = _base_median(c)
    r_ = rnd(ratio(c["total_demand"], c["total_plan"]), 2)
    terms_text = " and ".join(f"{s(d)} ÷ {s(p)}" for d, p in terms)
    print(f"  Collection base (Lumoda's world, {s(c['n'])} options): Σ demand {s(c['total_demand'])} ÷ Σ plan "
          f"{s(c['total_plan'])} = {s(r_, 2)}; the median of demand ÷ plan per option {s(med, 2)} (the middle "
          f"{'ratio' if len(terms) == 1 else 'two ratios averaged'}: {terms_text})")
    if v.scale == "full":
        ek.append((f"SCENE {z}: the Collection base is the {CANDIDATE_COUNT} options in scope", c["n"] == CANDIDATE_COUNT))
    ek.append((f"SCENE {z}: the Collection base's totals from the pairs",
               c["n"] == len(pairs) and c["total_demand"] == sum(d for d, _ in pairs)
               and c["total_plan"] == sum(p for _, p in pairs) and all(p > 0 for _, p in pairs)))
    ek.append((f"SCENE {z}: the Collection median recomputed from the pairs",
               _close(statistics.median(d / p for d, p in pairs), c["median_ratio"])
               and _close(sum(d / p for d, p in terms) / len(terms), c["median_ratio"])))
    k = AK(v, "oracles", "0", z)
    if k is None:
        print(f"  [missing: analysis.json oracles 0 {z}: the Collection base not compared with ORACLES' ΣD and Σq]")
    else:
        ek.append((f"SCENE {z}: the Collection base is ORACLES' path 0 ΣD and Σq (the same source)",
                   (c["n"], c["total_demand"], c["total_plan"]) == (k["n"], k["total_d"], k["total_q"])))
    return med


def _candidate_check(v: ReportData, z: str, r: dict, pool_share: float, median: float, ek: list) -> None:
    """A candidate row's contract (story.py module note): the balances, the lesson filter, the direction, the rule
    cuts and the model carries."""
    _, rule_cut, model_cut = _rule_record(v, z)
    o = r["option_id"]
    share = ratio(r["substituted"], r["demand_when_cut"])
    ek.append((f"SCENE {z} {o}: demand when cut = moved + lost",
               r["demand_when_cut"] == r["substituted"] + r["permanent_loss"]))
    ek.append((f"SCENE {z} {o}: the rule cut, the model carried", o in rule_cut and o not in model_cut and r["model_carries"]))
    ek.append((f"SCENE {z} {o}: the lesson (demand ÷ plan > the Collection median, contribution gap < 0)",
               r["plan_units"] > 0 and ratio(r["true_demand"], r["plan_units"]) > median and r["contribution_gap"] < 0
               and rnd(ratio(r["true_demand"], r["plan_units"]), 2) > median))
    ek.append((f"SCENE {z} {o}: substitution value = moved × neighbour unit gross profit; contribution gap = "
               "substitution − Lumoda contribution",
               _close(r["substitution_value"], r["substituted"] * r["neighbour_margin"])
               and _close(r["contribution_gap"], r["substitution_value"] - r["lumoda_contribution"])))
    ek.append((f"SCENE {z} {o}: the direction ({r['direction']}) is where the substitution share stands against the pool",
               share is not None and (share > pool_share if r["direction"] == "moved" else share < pool_share)))
    ek.append((f"SCENE {z} {o}: the group (Lumoda) = the neighbours in the rule's world + those the rule cut too",
               r["group_options"] == r["neighbour_options"] + r["cut_in_group"]
               and r["cut_in_group"] <= len(rule_cut) - 1))
    if r["direction"] == "lost":
        ek.append((f"SCENE {z} {o}: the rule cut no other option of the lost candidate's group",
                   r["cut_in_group"] == 0))


def _candidate_table(rows: list[dict]) -> None:
    _table(["direction", "rank", "option", "subcategory", "segment", "plan", "demand", "demand ÷ plan",
            "demand when cut", "moved to a neighbour", "substitution share", "other options in the group",
            "the rule cut too", "Lumoda contribution (TRY)", "neighbour unit gross profit (TRY)",
            "substitution value (TRY)", "option calculation: contribution gap (TRY)"],
           [[ROLE_NAMES[r["direction"]], str(r["rank"]), r["option_id"], r["subcategory"], r["price_segment"],
             s(r["plan_units"]), s(r["true_demand"]), s(ratio(r["true_demand"], r["plan_units"]), 2),
             s(r["demand_when_cut"]), s(r["substituted"]),
             pct(100 * ratio(r["substituted"], r["demand_when_cut"]), 2), s(r["group_options"]),
             s(r["cut_in_group"]), s(r["lumoda_contribution"]), s(r["neighbour_margin"], 2), s(r["substitution_value"]),
             signed(diff(r["lumoda_contribution"], r["substitution_value"], 0))] for r in rows])


def scene_section(v: ReportData, ek: list) -> None:
    h = H(v)
    sc, cands = h["scene"], h["candidates"]
    z = sc["season"]
    for zz in SEASONS:
        if cands.get(zz) is None:
            raise Missing(f"story.json candidates {zz}")
        pl = cands[zz]["pool"]
        if pl["model_carried"] != pl["cut"]:
            raise Missing(f"SCENE {zz}: 'the model carries all the rule's cuts (R13)' does not hold in the measurement: "
                          f"the rule cut {pl['cut']}, the model carried {pl['model_carried']}")
    print("Scene (Ruling R24; sku_rationalisation/story.py): path 0 (the published data). Pool: the options the rule "
          "cut (the model carries them all, R13; measured in both seasons). Lesson filter: demand (in Lumoda's world, "
          "the window) ÷ plan units above the season's Collection median (in the tail by plan, its demand above the "
          "middle of the Collection) and a contribution gap < 0 by the option calculation. Direction: moved to a "
          "neighbour if the substitution share (moved to a neighbour ÷ demand when cut) is above the pool's, lost if "
          "below; a lost candidate is also an option in whose group (the same subcategory and price segment) the rule "
          "cut no other option. The scene is the heads of the two directions of the first season with candidates in "
          "both.")
    print("The option calculation (not a measurement): contribution gap = substitution value − Lumoda contribution; "
          "Lumoda contribution = the option's spec §5 contribution in Lumoda's world; substitution value = moved to a "
          "neighbour × the neighbour group's unit gross profit (the same subcategory and price segment, the options "
          "not cut, the rule's world). Beside its total the measured gap of the path 0 rule run is printed; that gap "
          "only tests the option calculation. The headline is HEADLINE's path median.")
    pool_z = cands[z]["pool"]
    pool_share = ratio(pool_z["substituted"], pool_z["demand_when_cut"])
    sub(f"scene · {SEASON_NAMES[z]} [{z}]: two options side by side (the pool's substitution share "
        f"{pct(100 * pool_share, 2)})")
    med_z = _base_median(_collection(v, z))[1]
    both = [("moved", sc["moved"]), ("lost", sc["lost"])]
    _table(["role", "option", "name", "subcategory", "segment", "plan", "demand", "demand ÷ plan",
            "Collection median", "demand when cut", "moved to a neighbour", "lost", "substitution share"],
           [[ROLE_NAMES[role], r["option_id"], r["name"], r["subcategory"], r["price_segment"], s(r["plan_units"]),
             s(r["true_demand"]), s(ratio(r["true_demand"], r["plan_units"]), 2), s(med_z, 2),
             s(r["demand_when_cut"]), s(r["substituted"]), s(r["permanent_loss"]),
             pct(100 * ratio(r["substituted"], r["demand_when_cut"]), 2)]
            for role, r in both])
    _table(["role", "option", "other options in the group (Lumoda)", "the rule cut too", "neighbours in the rule's world",
            "neighbour sales (units)", "neighbour unit gross profit (TRY)", "Lumoda contribution (TRY)",
            "substitution value (TRY)", "option calculation: contribution gap (TRY)"],
           [[ROLE_NAMES[role], r["option_id"], s(r["group_options"]), s(r["cut_in_group"]), s(r["neighbour_options"]),
             s(r["neighbour_units"]), s(r["neighbour_margin"], 2), s(r["lumoda_contribution"]), s(r["substitution_value"]),
             signed(diff(r["lumoda_contribution"], r["substitution_value"], 0))]
            for role, r in both])
    for role, r in both:
        sibling = ("a sibling was cut too: the rule cut " + s(r["cut_in_group"]) + " more options of its group"
                   if r["cut_in_group"] else "the rule cut no other option of its group")
        print(f"  {ROLE_NAMES[role]} · {r['option_id']}: its group (subcategory, price segment) had "
              f"{s(r['group_options'])} other options in Lumoda's world; {sibling}, {s(r['neighbour_options'])} "
              "neighbours were left in the rule's world")
    for role, r in both:
        head = next((x for x in cands[z]["rows"] if x["direction"] == role and x["rank"] == 1), None)
        ek.append((f"SCENE: the {ROLE_NAMES[role]} option is the head of the candidate list", head == r and r["direction"] == role))
    ek.append((f"SCENE: the scene season is the first season with candidates in both directions ({z})",
               z == next(zz for zz in SEASONS if all(any(x["direction"] == y for x in cands[zz]["rows"])
                                                      for y in story_module.DIRECTIONS))))
    for zz in SEASONS:
        a = cands[zz]
        pl = a["pool"]
        kr, rule_cut, model_cut = _rule_record(v, zz)
        t = kr["diagnosis"]
        sub(f"candidates · {SEASON_NAMES[zz]} [{zz}], at most {s(story_module.CANDIDATE_COUNT)} per direction")
        med = _base_section(v, zz, ek)
        print(f"  the rule cut {s(pl['cut'])} options; the model carried {s(pl['model_carried'])} of them; carrying the "
              f"lesson {s(pl['lesson_carrying'])}. The cut options' plan units {s(pl['plan_units'])}, their demand in "
              f"Lumoda's world {s(pl['true_demand'])} (÷ plan {s(ratio(pl['true_demand'], pl['plan_units']), 2)}); "
              f"their demand when cut {s(pl['demand_when_cut'])} = moved to a neighbour {s(pl['substituted'])} + lost "
              f"{s(pl['permanent_loss'])} (substitution share "
              f"{pct(100 * ratio(pl['substituted'], pl['demand_when_cut']), 2)})")
        print(f"  the option calculations' total {signed(pl['contribution_gap'])} TRY; the measured contribution gap "
              f"of the path 0 rule run {signed(a['measured_contribution_gap'])} TRY (the "
              f"{signed(diff(pl['contribution_gap'], a['measured_contribution_gap'], 0))} TRY between is the effects "
              "the option calculation does not see, not split over the options). This measured gap only tests the "
              "option calculation; the headline is HEADLINE's path median.")
        _candidate_table(a["rows"])
        ek.append((f"SCENE {zz}: pool = the rule run's diagnosis (count, plan, demand, moved, loss)",
                   pl["cut"] == t["cut_count"] == len(rule_cut) and pl["plan_units"] == t["cut_plan_units"]
                   and pl["true_demand"] == t["cut_true_demand_lumoda"]
                   and pl["demand_when_cut"] == t["cut_true_demand"] and pl["substituted"] == t["substituted"]
                   and pl["permanent_loss"] == t["permanent_loss"]))
        ek.append((f"SCENE {zz}: the model carried = the rule's cuts − the model's cuts",
                   pl["model_carried"] == len(rule_cut - model_cut)))
        ek.append((f"SCENE {zz}: the model carries all the rule's cuts (R13)",
                   pl["model_carried"] == pl["cut"] and not (rule_cut & model_cut)))
        ek.append((f"SCENE {zz}: the measured gap = the run's contribution_gap",
                   _close(a["measured_contribution_gap"], kr["contribution_gap"])))
        share_zz = ratio(pl["substituted"], pl["demand_when_cut"])
        for r in a["rows"]:
            _candidate_check(v, zz, r, share_zz, med, ek)


DEMO_CARDS = {"cut_options": 0, "carried_options": 0, "cut_plan_units": 0, "cut_demand_units": 0,
              "moved_to_neighbour_units": 0, "lost_demand_units": 0, "subcategory_gap_mtry": 2}
DEMO_HEADERS = ["cut", "carried", "the cut options' plan", "demand for the cut options", "moved to a neighbour",
                "lost", "subcategory gap (TRY m)"]


def demo_cards(h: dict) -> dict:
    """The demo cards per (arm, season) (`DEMO_CARDS`; `scenarios.py` carries the same values to the site file): the
    counts from story.json's raw measurement, the gap in TRY m from the two printed two-decimal contributions
    (`diff`)."""
    d = h["demo"]
    out = {}
    for z in SEASONS:
        sz = d["seasons"][z]
        for arm in d["arms"]:
            x = sz["arms"][arm]
            out[(arm, z)] = {
                "cut_options": len(x["cut"]), "carried_options": len(sz["options"]) - len(x["cut"]),
                "cut_plan_units": int(x["cut_plan_units"]), "cut_demand_units": int(x["cut_demand"]),
                "moved_to_neighbour_units": int(x["substituted"]), "lost_demand_units": int(x["permanent_loss"]),
                "subcategory_gap_mtry": diff(mtry(sz["sub_contribution_lumoda"]), mtry(x["sub_contribution"]), 2) + 0.0}
    return out


def demo_section(v: ReportData, ek: list) -> None:
    h = H(v)
    d = h["demo"]
    sc = d["subcategory"]
    if sc != h["scene"]["lost"]["subcategory"]:
        raise Missing(f"DEMO: the subcategory ({sc}) is not the scene's lost option's "
                      f"({h['scene']['lost']['subcategory']})")
    print(f"Demo (Ruling R25): {sc} options (the subcategory of the scene's lost option), path 0, arm × season. The "
          "cards are carried to the site file (`scenarios.py`) from this table (report.demo_cards). The demand for the "
          "cut options is in the arm's world (= moved to a neighbour + lost). Subcategory contribution: the part of "
          "the spec §5 contribution that falls on the subcategory (every line and season; substitution stays inside "
          "the subcategory); gap = arm − Lumoda, from the printed two-decimal contributions.")
    cards = demo_cards(h)
    for z in SEASONS:
        sz = d["seasons"][z]
        lum = rnd(mtry(sz["sub_contribution_lumoda"]), 2)
        sub(f"{SEASON_NAMES[z]} [{z}]: {sc}, {s(len(sz['options']))} Collection options; the subcategory "
            f"contribution in Lumoda {s(lum, 2)} TRY m")
        rows = []
        for arm in d["arms"]:
            x, c = sz["arms"][arm], cards[(arm, z)]
            rows.append([arm_name(arm)] + [s(c[k], o) for k, o in DEMO_CARDS.items()]
                        + [s(rnd(mtry(x["sub_contribution"]), 2), 2)])
            game_cut = set() if arm == LUMODA else set(R(v, 0, arm, z)["cut"])
            ek.append((f"DEMO {z} {arm}: cut = game.json's cut ∩ {sc}",
                       x["cut"] == ordering.sort_values(game_cut & set(sz["options"]), "option_id")))
            ek.append((f"DEMO {z} {arm}: the cut options' demand = moved to a neighbour + lost",
                       x["cut_demand"] == x["substituted"] + x["permanent_loss"]))
            if arm == LUMODA or R(v, 0, arm, z)["same_as_lumoda"]:
                ek.append((f"DEMO {z} {arm}: the run is Lumoda's → no cut, gap 0",
                           not x["cut"] and x["cut_demand"] == 0 and x["sub_contribution"] == sz["sub_contribution_lumoda"]))
        _table(["arm"] + DEMO_HEADERS + ["arm contribution (TRY m)"], rows)
        ek.append((f"DEMO {z}: the arms are story.py's demo arms", list(d["arms"]) == list(story_module.DEMO_ARMS)))


LIMITS = (
    "quality rejection: defective goods rejected at QC go back to the supplier and are not a cost in the "
    "contribution (Ruling R17); supply is the goods that enter the DC. In the cut mode the defect rate comes from "
    "Lumoda's world and is proportional across the arms.",
    "no markdown is applied to a cut option: its price stays at the list price (Ruling R16; you do not mark down "
    "goods you do not carry).",
    "the model's carry side: sales above the plan (the RPT's extra buy) are not counted; it only understates carrying.",
    "the model's cut side: the leftover risk of the extra units given to the kept options is ignored (the extra "
    "units always sell); it leans towards cutting.",
    "the cost of complexity (samples, design, catalogue, DC handling) is not in Lumoda (spec §8): this gain of "
    "cutting is not measured.",
    "the transfer share is the generator's assumption: a single round, only the same (store, subcategory, price "
    "segment) group (spec §2).",
    "a cut option stays in the range (the range width does not change): no free gain from the n^0.6 growth is "
    "written to cutting (spec §2).",
    "the supplier choice and capacity are fixed; the kept options' extra buy cannot exceed the capacity (Ruling R1).",
)


def limits_section(v: ReportData, ek: list) -> None:
    print("The measurement's assumptions and what is out of scope (the article says so in \"What is hard in your "
          "data\"):")
    for x in LIMITS:
        print(f"  - {x}")
    holds, basis = transfer_basis(v)
    if holds:
        print("  - the transfer-share estimate comes out low (TRANSFER): the share read from the stockouts is below "
              f"the truth; the model sees too little transfer, oracle_share knows the truth. Measurement: {basis}.")
    elif v.draft:
        print(f"  [missing: the claim 'the estimate is low' does not hold in the measurement, not printed: {basis}]")
    else:
        raise Missing(f"LIMITS: the claim 'the estimate is low' does not hold in the measurement ({basis})")


# ---------------------------------------------------------------------------
# CONSERVATION
# ---------------------------------------------------------------------------


def conservation_section(v: ReportData, ek: list) -> None:
    count = 0
    for k in grid():
        if not (k.name in v.valid or (v.draft and k.name in v.present)):
            continue
        e = K(v, k.name)
        if k.arm == LUMODA:
            for z in SEASONS:
                kt = e["seasons"][z]["contribution"]
                ek.append((f"{k.name} ({z}): contracts", not _conservation_text(e["seasons"][z]["conservation"])))
                ek.append((f"{k.name} ({z}): contribution = game season + other",
                           _close(kt["contribution"], kt["game_season"]["contribution"] + kt["other"]["contribution"])))
        else:
            kt = e["contribution"]
            ek.append((f"{k.name}: contracts ({', '.join(CONSERVATION_FIELDS)})",
                       e.get("valid") is True and not _conservation_text(e["conservation"])))
            ek.append((f"{k.name}: contribution = game season + other",
                       _close(kt["contribution"], kt["game_season"]["contribution"] + kt["other"]["contribution"])))
            ek.append((f"{k.name}: cut count = list = diagnosis",
                       e["cut_count"] == len(e["cut"]) == e["diagnosis"]["cut_count"]))
            if e.get("value_summary"):
                ek.append((f"{k.name}: the valuation's cuts = the cut options", e["value_summary"]["cut"] == e["cut_count"]))
                if v.scale == "full":
                    ek.append((f"{k.name}: the candidates are the {CANDIDATE_COUNT} in scope",
                               e["value_summary"]["n"] == CANDIDATE_COUNT))
            ek.append((f"{k.name}: measured with its path's Lumoda run",
                       e.get("lumoda_key") == (v.game["runs"].get(lumoda_name(k.path)) or {}).get("key")))
        count += 1
    ek.append(("every run of the grid valid and measured", v.draft or len(v.valid) == len(grid())))
    ek.append(("game.json stop empty", v.draft or not v.game.get("stop")))
    if v.scale == "full":
        ek.append(("path 0 learns from the published v4",
                   str((v.game["runs"].get(lumoda_name(0)) or {}).get("source_identity", "")).startswith("v4:")))
    n = conservation(ek)
    print(f"  {s(n)} checks held: the contracts of {s(count)} runs ({', '.join(CONSERVATION_FIELDS)}), the contribution "
          "parts, the cut counts, the contribution gaps and game.json's cost table, the diagnosis totals, the oracle "
          "valuation, the transfer gaps.")
    print("  every run measured with today's measure and decision code and with its path's current Lumoda run; its key "
          "is the key of today's code, data and library versions and the run is in the cache.")
    print(f"  game.json measure code {v.measure_code[:12]}; decision code {v.decision_code[:12]}; analysis.json "
          f"{(v.analysis or {}).get('code', '—')[:12]}.")


SECTIONS = [
    ("DISCOVERY", discovery_section), ("TRANSFER", transfer_section), ("CUTS", cuts_section),
    ("HEADLINE", headline_section), ("ORACLES", oracles_section), ("DIAGNOSIS", diagnosis_section),
    ("DEPTH", depth_section), ("SCENE", scene_section), ("DEMO", demo_section), ("LIMITS", limits_section),
    ("CONSERVATION", conservation_section),
]


def body(v: ReportData) -> None:
    """Every section in order; conservation last (AssertionError if it fails). In a draft a section raising
    `Missing` is skipped."""
    print("SKU rationalisation — the v4 report. Source: output/game.json (python -m sku_rationalisation.game), "
          "output/analysis.json (analysis.py), output/story.json, output/decisions/.")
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
        except (KeyError, TypeError) as e:
            if not v.draft:
                raise Missing(f"{name}: a missing or broken field in the input ({type(e).__name__} {e})") from e
            print(f"  [missing field: {type(e).__name__} {e}]")
            skipped.append(name)
    if v.draft:
        print(f"\n{DRAFT_MARK}: {s(len(v.missing))} missing or old inputs, {s(len(skipped))} sections skipped "
              f"({', '.join(skipped) or '—'}; this output cannot be a source for the articles):")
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
