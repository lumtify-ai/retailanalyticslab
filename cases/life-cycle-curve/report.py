"""Every number the Life-cycle curve series publishes (6 articles, `/range-plan/life-cycle-curve/`) is printed
from here (v4).

    cd cases\\life-cycle-curve
    set PYTHONIOENCODING=utf-8 && ..\\..\\.venv\\Scripts\\python -m life_cycle_curve.game accuracy   # output/game.json: accuracy
    set PYTHONIOENCODING=utf-8 && ..\\..\\.venv\\Scripts\\python -m life_cycle_curve.game money      # output/game.json: runs, cost
    set PYTHONIOENCODING=utf-8 && ..\\..\\.venv\\Scripts\\python analysis.py                         # output/analysis.json (no runs)
    set PYTHONIOENCODING=utf-8 && ..\\..\\.venv\\Scripts\\python report.py                           # output/report.txt
    set PYTHONIOENCODING=utf-8 && ..\\..\\.venv\\Scripts\\python report.py --draft                   # output/report-draft.txt
    set PYTHONIOENCODING=utf-8 && ..\\..\\.venv\\Scripts\\python number_check.py                     # are the articles' numbers here

A standing rule: a new number goes in here before it goes into an article; the number check checks that every
number of the articles appears in this output. The numbers are printed in English (thousands comma, decimal
point, `12.34%`, `−0.32`). Made-up numbers are forbidden. The **report** may print calendar dates, years and
season codes; the articles may not (the check's business is the articles).

The sections (`SECTIONS`, in this order):

    DISCOVERY      the record table and the sibling exposure numbers (published data), the records the grid
                   saw, the hidden truth's measurement coverage, the demand the phase ÷ window rule sees
    ACCURACY       arm × season and arm × subcategory (waves **pooled**, F3); the two pooled measures (WAPE
                   and symmetric WAPE) **side by side**; the ablation and the sweep; path medians
    SCENE          the story's single cell (`output/scene.json`, `python -m life_cycle_curve.story`): E1 and the
                   truth side by side over the phase 2 weeks, and the scene's place in the **pool** (wave
                   breakdown, medians, percentiles) — the answer to "did you pick a freak cell"
    DECOMPOSITION  the make-up of the TRUTH's trend (component ratios, log shares, the non-life multiplier) and
                   the bias per arm; this section does not say **where** an arm's error is
    MONEY          the `opt` arm's season contribution, `cost` (headline E3 − E1), the SIDE EFFECTS on a
                   **separate row**
    CONTROL        the `rule` arm and the calibration table (the table is flat: it does not say "α was found")
    LIMITS         the limits of the measurement and of the reading; the conservation count at the end

**Why two measures are printed side by side.** The two correction candidates (E2a stratified link, E2b
regression cleaning) are **not put in the same order** by the measures: E2b is better on both pooled
measures (WAPE, symmetric WAPE), E2a on late-phase bias and in the tail. The report therefore prints the two
columns together, writes the best arm per measure separately and **builds no single best-arm row**.

**Conservation.** In every section the printed values are checked for internal consistency (totals, ratios,
cross sources) and every gap is computed **from the printed values** (`diff`): a gap row can be rebuilt by
hand from two numbers printed in the same report. If a check fails not a single line goes to stdout,
`output/report.txt` is **not written**, the message goes to stderr and the exit code is 1. `--draft` passes
over the sections resting on a missing input with "[missing: …]" (exit 2) and writes to a **separate** file
(`output/report-draft.txt`): that output cannot be a source for the articles and `number_check` rejects a
report containing "DRAFT".

The conservation count is two numbers: the **distinct kind** (a separate falsifiable check) and the
**instance** (how many cells that check ran in). The loop checking the same identity on 110 accuracy rows is one
kind, 110 instances.

Money is in TRY m (two decimals), measure values three decimals, percentages two decimals, units whole numbers.
The definitions are in the notes of `life_cycle_curve/metrics.py`, `analysis.py` and Markdown calendar's
`metrics.py`. This file reads no data and runs no simulation.
"""

import argparse
import contextlib
import io
import json
import math
import os
import statistics
import sys
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import analysis
from life_cycle_curve import constants, game, metrics, ordering, referee, story
from life_cycle_curve import environment as environment_module

ROOT = Path(__file__).resolve().parent
REPORT_NAME = "report.txt"
# A draft writes to a **separate** file: `output/report.txt` is the series' single source of truth and the number
# check looks for every number of the articles there; putting an output with skipped sections on that path would
# mislead the check
DRAFT_NAME = "report-draft.txt"
# The floors come from **measured** numbers (round 4): the real report printed 130 distinct kinds / 3,223
# instances, the fake record 130 kinds / 3,067 instances. `conservation()` enforces both.
#   Kind floor = the measured kind count − 1: the **only** kind that can legitimately vanish on a correct record is
#   `MONEY/side effects·apart from the headline` (if the headline and side-effect medians are exactly zero in all
#   its cells those cells are dropped). More than that means a conservation family never ran.
#   Instance floor 3,040 = 27 below the smaller of the two records (3,067): the zero-zero drops (at most 3) and
#   path 0's Lumoda calibration blocks (10 instances) stay inside that margin; a collapsed loop (hundreds of
#   instances) does not.
CHECK_FLOOR = 3_040          # at least this many conservation **instances**
# The kind count is a property of the **code** (not a measurement of the world): so it is pinned as an exact
# number and changing it is a deliberate act. If a conservation family vanishes silently the test turns red.
# 130 → 131 (Task 9, step 0b): `DECOMPOSITION/make-up·printed product equals the actual`. The block now builds
# the `product` column from the **printed** cells and claims the window it prints (0.002); a check enforces
# that claim like its sibling in the `log share` block. The raw equality (`product gives the actual`) stays as
# well: one defends the printing path, the other the mathematics.
# 131 → 152 (Task 9b): the SCENE section. Twenty-one kinds — the record check pinning that the scene is the head
# of the candidate list, the weekly table's own arithmetic (excess = printed E1 − printed actual), the cell
# summary rebuilt from the weeks two ways (day-weighted ratio, plain ratio, unit sum, unit definition), the
# count / range / percentile bounds of the pool measurements, and the measurement the section's preface rests
# on (the scene's subcategory is the largest in weight and in bias in ACCURACY: `finding`).
# 152 → 154 (Task 9b, fix round 1): the review tied two printed sentences to a measurement.
# `SCENE/location·the option's E1 ratio same across stores` (`finding`) defends the sentence "the E1 ratio is
# the same in all the option's stores, the actual ratio is what changes"; `SCENE/location·cell count between
# options and stores` (tripwire) pins **what is counted** (a measurement counting options instead of cells
# passed the wave-sum identity). The log is read together with this line: when the number changes its reason
# is written here too.
CHECK_KIND_COUNT = 154
CHECK_KIND_FLOOR = CHECK_KIND_COUNT - 1   # the floor the report itself enforces (one kind may vanish)
SEASONS = constants.TEST_SEASONS
TOTAL = "total"
SEASON_LABELS = {"AW24": "AW24 (winter)", "SS25": "SS25 (summer)", TOTAL: "both seasons"}
LUMODA = "lumoda"
MAIN_PATH = 0                   # the articles' scene; the other paths are in the path-median row
ARMS = constants.ARMS
MONEY_ARMS = constants.MONEY_ARMS
ABLATIONS = ("E2b_diff", "E2b_level")
SWEEP = tuple(game.sweep_label(b, t) for b, t in game.E2A_SWEEP)
CONSERVATION_FIELDS = ("rpt_identical", "initial_allocation_identical", "supply_identical", "ladder",
                       "no_shallowing", "window", "calendar_floor")
# `totals` is the **sum** of two runs: only additive metrics are read from there
ADDITIVE = ("contribution", "season_revenue", "outlet_revenue", "total_revenue", "gross_profit", "supply_units",
            "supply_cost", "markdown_try", "exit_left_units", "exit_left_store_units", "exit_left_dc_units",
            "dead_stock_units", "dead_stock_cost")
ARM_DESCRIPTIONS = {
    "E0": "raw sales (no stockout or day-character correction)",
    "E1": "today's method (the site's learning: in-stock days + day-character division)",
    "E2a": "stratified link (the lowest bin of sibling stockout)",
    "E2b": "regression cleaning (exposure as a continuous variable)",
    "E3": "oracle (the hidden truth's trend)",
    "E2b_diff": "a dropped regression form: regression of the weekly difference (not a main arm)",
    "E2b_level": "a dropped regression form: level regression (not a main arm)",
}
NARRATIVE_ASSUMPTIONS = {
    "cast": "Pelin is the planner and owns the life-cycle curve (K10); Ali and Veli are allocators, Pars is the "
            "analyst who opens the data — the cast is narrative, it does not come from the measurement",
    "phase": "\"phase 1\" full price, \"phase 2\" the markdown period; \"window\" the 28 days before the decision "
             "(`metrics.phase_weeks`; the weeks are counted from the launch)",
    "tail": f"\"tail\" is week {metrics.TAIL_WEEK} after the launch and later (R6)",
    "same_goods": "the arms sell the same goods: the supply (units and cost value) is exactly the same in every arm "
                  "(Markdown calendar R4), so the contribution gap = the revenue gap",
}


class Missing(Exception):
    """An input the report rests on is missing or old (stderr, exit 1; in a draft the section is skipped)."""

    def __init__(self, *items: str):
        super().__init__("; ".join(items))
        self.items = list(items)


# ---------------------------------------------------------------------------
# Format (the rules of the Markdown calendar report)
# ---------------------------------------------------------------------------


def _none(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _is_zero(text: str) -> bool:
    return text.lstrip("-−").replace(".", "").replace(",", "").strip("0") == ""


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


def pct_of(x, decimals: int = 2) -> str:
    """A percentage, x a ratio: 0.1234 → 12.34%."""
    return "—" if _none(x) else pct(100 * float(x), decimals)


def signed(x, decimals: int = 0) -> str:
    text = s(x, decimals)
    return text if text.startswith("−") or text == "—" or _is_zero(text) else "+" + text


def diff(a, b, decimals: int = 0) -> float:
    """b − a, both **as printed** with `decimals` decimals (a gap is computed from the printed values)."""
    return rnd(rnd(b, decimals) - rnd(a, decimals), decimals)


def ratio(a, b, decimals_a: int = 0, decimals_b: int = 0) -> float | None:
    """a ÷ b, both as printed (None if the denominator is zero as printed)."""
    denominator = rnd(b, decimals_b)
    return rnd(a, decimals_a) / denominator if denominator else None


def mtry(x) -> float:
    return float(x) / 1e6


def ratio3(x) -> str:
    """A measure ratio (WAPE, bias, multiplier): three decimals."""
    return "—" if _none(x) else s(x, 3)


def direction(x, plus: str, minus: str, same: str = "the same") -> str:
    return plus if x > 0 else minus if x < 0 else same


def heading(text: str) -> None:
    print(f"\n=== {text} ===")


def sub(text: str) -> None:
    print(f"\n--- {text} ---")


def table(headers: list[str], rows: list[list[str]]) -> None:
    if not rows:
        print("  " + "  ".join(headers))
        return
    width = [max(len(b), *(len(r[i]) for r in rows)) for i, b in enumerate(headers)]
    print("  " + "  ".join(b.ljust(g) for b, g in zip(headers, width)))
    for r in rows:
        print("  " + "  ".join(c.ljust(g) for c, g in zip(r, width)))


# ---------------------------------------------------------------------------
# Conservation
# ---------------------------------------------------------------------------


# Conservation **classes** (the printed count is split by them; the values are the printed labels).
# Why: a kind count above 120 must not be read as "120 independent identities". Definitions:
#   identity    compares two independently produced values — two computations (total, ratio, gap), two sources
#               (analysis.json ↔ game.json), or two separate record fields (a run's `lumoda_key` ↔ the Lumoda
#               run's `key`). A wrong number falls here.
#   tripwire    a range bound — it may be one- or two-sided (x > 0, a ≤ b, 0 ≤ x ≤ 1). It falls on a broken
#               record and **never** on correct data: not an identity, an alarm wire.
#   record      restates a single line of another module (e.g. `analysis.measure_exposure`'s share) or checks the
#               record's own shape / set / count / flag. It falls only on an old or hand-edited JSON.
#   finding     says the measurement a printed sentence rests on still holds (if it falls the sentence is
#               wrong). Its members are listed in `FINDINGS` (the two readings of LIMITS and SCENE's subcategory
#               reason); writing the number here goes stale with every addition.
#   reinforcement  an equality **implied** by two other checks, but stricter than them: it also closes the
#               inside of the rounding band. Not an independent identity; if deleted a window opens inside the
#               band (see `ACCURACY/oracle·bias one`, measured window ≈ 2·10⁻³).
CLASSES = {"identity": "identity", "tripwire": "range tripwire",
           "record": "record check", "finding": "measured reading", "reinforcement": "strict repeat"}

# The **legend** the report prints: each class's definition. This is the only text reaching the reader, so it is
# printed from the dict and a test enforces that every printed class is defined here (round 4 Important: the
# paragraph described four classes while the count line counted five, and the tripwire was called "one-sided").
CLASS_DEFINITIONS = {
    "identity": "compares two independently produced values — two computations (total, ratio, gap), two "
                "sources (analysis.json ↔ game.json) or two separate record fields. A wrong number falls "
                "here.",
    # Neither the **count** of members nor a **proportional qualifier** is written: the code computes neither,
    # every hand-written number goes stale with the next kind and "most / some" is an unmeasured claim about a
    # distribution too. Round 3 said "all one-sided", round 4 "one two-sided", round 5 "most one-sided"; the
    # first two were wrong, the third right but not computed. The right thing is the unquantified sentence.
    "tripwire": "a range bound: it may be one- or two-sided — e.g. `x > 0`, `a ≤ b`, "
                "`0 ≤ x ≤ 1`. It falls on a broken record and never on correct data: not an identity, "
                "an alarm wire.",
    "record": "restates a single line of another module or checks the record's own shape, set or count; "
              "it falls only on an old or hand-edited JSON.",
    "finding": "says the measurement a printed sentence rests on still holds; if it falls that sentence is "
               "wrong.",
    # The measured window is **not printed**: the two members' windows are in different units and four orders
    # of magnitude apart (ratio band ≈ 2·10⁻³ ↔ TRY 0.02m), one number cannot describe both.
    "reinforcement": "an equality **implied** by two other checks, but stricter than them: it also closes the "
                     "inside of the rounding window the printed values leave. Not an independent "
                     "identity; it may have no isolating mutation.",
}

TRIPWIRE = frozenset({
    "DISCOVERY/records·cells fewer than rows", "DISCOVERY/records·options and stores fewer than cells",
    "DISCOVERY/exposure·range", "DISCOVERY/exposure·rows without siblings below rows",
    # A one-sided inequality between two measured means (not an identity; round 2 review)
    "DISCOVERY/exposure·CONTINUITY a subset of siblings",
    # A two-sided bound (min < chosen < max); its neighbour `·grid edge agrees with the record` is an identity
    "CONTROL/calibration·not at the grid edge",
    "DISCOVERY/referee·measured above dropped", "DISCOVERY/window·group count",
    "DISCOVERY/window·empty-window share immaterial", "DISCOVERY/window·shares sum below 1",
    "ACCURACY/row·measures not negative", "ACCURACY/row·curve length ordered",
    "ACCURACY/row·curve groups exist", "ACCURACY/breakdown·subcategory weight positive",
    # SCENE: order and range bounds (they fall on a broken record, never on a correct measurement)
    "SCENE/scene·candidates ordered by excess", "SCENE/week·days whole",
    "SCENE/location·pool ranges ordered", "SCENE/location·percentiles ordered",
    "SCENE/location·cell counts at or above percentiles", "SCENE/location·scene within the sets' ranges",
    # Round 1 review m5: `·wave cells add up to the pool` pins that the partition is a partition but not **what
    # is counted** (a `_summary` counting options instead of cells still passed that identity: 7+8+9 = 24). This
    # two-sided bound pins it: in a set of cells (option × store) the store count cannot exceed the cells, and
    # the cells cannot exceed the option × store product.
    "SCENE/location·cell count between options and stores",
    "DECOMPOSITION/make-up·phase ratios positive", "MONEY/metric·positive supply",
    "MONEY/metric·gross profit above contribution", "MONEY/metric·markdown below revenue",
    "MONEY/metric·marked-down option count", "LIMITS/tail·unweighted numbers present"})

RECORD_CHECKS = frozenset({
    "DISCOVERY/records·subcategory count", "DISCOVERY/exposure·unmeasurable share from printed values",
    "DISCOVERY/exposure·unmeasurable bin −1", "DISCOVERY/exposure·bin edges increasing",
    "DISCOVERY/exposure·bin count", "DISCOVERY/exposure·percentiles ordered",
    "DISCOVERY/referee·season label", "SCENE/source·path, season and subcategory",
    # Round 1 review I1: `·head of the candidate list` is **not an identity**. The record reads the scene twice
    # but derives it once (`story.record`: which cell it is comes from `candidates[0]`, the chart row is found
    # with those ids), so the eight compared fields agree by construction on the writing side: this check only
    # catches an old or hand-edited `scene.json` — exactly the definition of a record check. Measurement drift is
    # caught by the `data` marked test.
    "SCENE/scene·head of the candidate list",
    "ACCURACY/grid·arm set", "ACCURACY/grid·path set", "ACCURACY/grid·season set",
    "ACCURACY/grid·scale", "ACCURACY/grid·row count", "ACCURACY/grid·row set unique",
    "ACCURACY/row·sweep label", "ACCURACY/sweep·cell set",
    "ACCURACY/breakdown·tail start", "DECOMPOSITION/make-up·component set",
    "DECOMPOSITION/source·decomposition arm",
    "DECOMPOSITION/log share·no share without a fall",
    "MONEY/grid·no curve overlap", "MONEY/run·valid",
    "MONEY/run·contracts", "MONEY/run·curve label", "MONEY/run·curve identity present",
    "MONEY/run·option table recorded",
    "MONEY/total·valid", "MONEY/total·arm set", "MONEY/total·run list",
    "MONEY/cost·key set", "MONEY/cost·path count", "MONEY/side effects·separate key",
    "CONTROL/rule·sees no curve", "CONTROL/rule·arm label", "CONTROL/calibration·scale",
    "CONTROL/calibration·grid row count",
    "CONTROL/calibration·grid values unique"})

# The measurement a printed sentence rests on: if it falls the sentence is wrong, so it is checked.
# `SCENE/source·heaviest and most biased subcategory` belongs here: SCENE's preface says the scene's subcategory
# is the largest in the two ACCURACY tables, and that sentence rests on this measurement.
FINDINGS = frozenset({"LIMITS/asymmetry·E0 under-forecasts", "LIMITS/tail·light",
                      "SCENE/source·heaviest and most biased subcategory",
                      # SCENE's sentence "the `E1 ratio` is the same in all the option's stores, the `actual
                      # ratio` is what changes" rests on this measurement (round 1 review C1)
                      "SCENE/location·the option's E1 ratio same across stores"})

# `·forecast equals actual` + `row·phase 1/2 bias from printed values` imply this, but only up to `ratio_band`:
# in the measured band (denominator ≈ 0.61) the window is ≈ 2·10⁻³, so a broken `bias_phase2` could stay inside
# that window and escape the other two. So it was not deleted; its class was made honest.
# `MONEY/same goods·contribution gap exactly the revenue gap` belongs here too: given `contribution = revenue −
# supply_cost` (checked in every record) and `supply_cost` byte-equal across arms (checked), the raw equality
# **can be derived**. It stays anyway: it closes the TRY 0.02m window the printed equality leaves and shows in
# one line that the two premises hold together. There is **no** isolating mutation (the only way to break it is
# to break the supply equality, which drops the neighbouring check) — so it does not count as an independent
# identity.
REINFORCEMENTS = frozenset({"ACCURACY/oracle·bias one",
                            "MONEY/same goods·contribution gap exactly the revenue gap"})


def check_class(kind: str) -> str:
    """The class of a conservation kind (`CLASSES`); a kind in none of the lists counts as an **identity**."""
    if kind in TRIPWIRE:
        return "tripwire"
    if kind in RECORD_CHECKS:
        return "record"
    if kind in FINDINGS:
        return "finding"
    if kind in REINFORCEMENTS:
        return "reinforcement"
    return "identity"


def check(checks: list, kind: str, text: str, ok) -> None:
    """A conservation instance: `kind` is the name of the falsifiable check (it starts with the section name),
    `text` the cell it ran in. The same `kind` can run in many cells: one **kind**, many **instances** in the
    count. The class derives from the `kind` name (`check_class`), so the classification stays in one place."""
    checks.append((kind, text, bool(ok), check_class(kind)))


def band(parts: int, decimals: int = 2) -> float:
    """The allowed rounding band between the sum of `parts` printed values and the printed sum: each print shifts
    by at most half a unit in the last place, and the sum's own print adds one more half unit."""
    return 0.5 * 10.0 ** -decimals * (parts + 1)


def diff_band(parts: int = 1, decimals: int = 2) -> float:
    """The window `parts` `diff()` results are compared in. `diff(a, b, n)` rounds both operands to their
    printed place and subtracts, so it shifts at most two half units from the **real** gap; when two `diff`s are
    compared the window is twice that. The print of a raw gap in the record adds a separate half unit: that
    comparison is made with `band(2)`."""
    return parts * 2 * 0.5 * 10.0 ** -decimals


def ratio_band(num, den, decimals: int = 3) -> float:
    """The rounding band of the printed `num` ÷ the printed `den` (error propagation: wide when the denominator
    is small). The ratio's own print adds half a unit too."""
    step = 0.5 * 10.0 ** -decimals
    q = rnd(den, decimals)
    if q == 0:
        return float("inf")
    return step + step * (1.0 + abs(rnd(num, decimals) / q)) / abs(q)


def ratio_holds(value, num, den, decimals: int = 3) -> bool:
    """Can the printed ratio be rebuilt from the printed numerator and denominator (band `ratio_band`)."""
    if _none(value) or _none(num) or _none(den) or rnd(den, decimals) == 0:
        return False
    return abs(rnd(value, decimals) - rnd(num, decimals) / rnd(den, decimals)) <= ratio_band(
        num, den, decimals)


def sign(x) -> str:
    """The same alphabet as `metrics._sign` (ASCII): it must be comparable with the record's `direction`."""
    return "+" if x > 0 else "-" if x < 0 else "0"


def close(a, b, rtol: float = 1e-9, atol: float = 1e-12) -> bool:
    """Are two numbers (or Nones) equal; Nones are equal only to each other."""
    if a is None or b is None:
        return a is None and b is None
    if _none(a) or _none(b):
        return False
    return abs(float(a) - float(b)) <= atol + rtol * max(abs(float(a)), abs(float(b)))


def conservation(checks: list, floor: bool = True) -> tuple[int, int, dict]:
    """Every check must hold; if one does not, `AssertionError` (with its kind and cell). The kind and instance
    **floors** are enforced here too: a report that lost half its kinds must not print silently (the floor is not
    a test's claim, it is the report's own rule). `floor=False` is only for the **draft** mode: sections are
    skipped knowingly there and the kind count is naturally low (a draft is no source for the articles anyway).

    Returns: (instance count, distinct kind count, class → kind count)."""
    if not checks:
        raise AssertionError("conservation: no checks at all")
    failures = [f"{kind} · {text}" for kind, text, ok, _class in checks if not ok]
    if failures:
        n = len(failures)
        raise AssertionError(f"conservation broken ({s(n)} checks):\n  " + "\n  ".join(failures[:40]))
    kinds = {kind for kind, _t, _o, _c in checks}
    classes: dict = {}
    for kind in kinds:
        classes[check_class(kind)] = classes.get(check_class(kind), 0) + 1
    if floor and (len(checks) < CHECK_FLOOR or len(kinds) < CHECK_KIND_FLOOR):
        raise AssertionError(
            f"conservation floor not met: {s(len(kinds))} distinct kinds / {s(len(checks))} instances "
            f"(at least {s(CHECK_KIND_FLOOR)} kinds, {s(CHECK_FLOOR)} instances). A conservation family may "
            "never have run: one of the sections raised `Missing` and was skipped, or a loop is empty.")
    return len(checks), len(kinds), classes


def buffered(body_) -> tuple[int, str]:
    """Runs `body_()` with stdout buffered: (0, text), or (1, "") if conservation breaks."""
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            body_()
    except AssertionError as e:
        print(e, file=sys.stderr)
        return 1, ""
    except Missing as e:
        print("Missing: " + "\n  ".join(e.items), file=sys.stderr)
        return 1, ""
    return 0, buffer.getvalue()


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


@dataclass
class ReportData:
    game: dict
    analysis: dict | None
    calibration: dict | None
    output: Path
    scale: str = "full"
    draft: bool = False
    missing: list = field(default_factory=list)
    paths: tuple = constants.PATHS
    seasons: tuple = SEASONS
    scene: dict | None = None


def _json(path: Path) -> dict | None:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def grid_names(paths=constants.PATHS, seasons=SEASONS) -> list[str]:
    """Every money run the report expects (`game.grid_list`: 5 × (1 + 2 × 5) = 55)."""
    return [mr.spec.name for mr in game.grid_list(paths, seasons, MONEY_ARMS, control=True)]


def prepare(setup=None, draft: bool = False, analysis_code: str | None = None) -> ReportData:
    """Reads the inputs in `output/` and checks their freshness. In the strict mode a missing or old input is
    `Missing`; in a draft it is written into `ReportData.missing`. `game.json` is needed in both modes."""
    setup = setup or environment_module.setup()
    output = Path(setup.output)
    o = _json(output / "game.json")
    if o is None:
        raise Missing(f"no {output / 'game.json'}: first python -m life_cycle_curve.game all")
    problems = []
    if o.get("scale") != setup.scale:
        problems.append(f"game.json is at scale {o.get('scale')} (expected {setup.scale})")
    if "accuracy" not in o:
        problems.append("game.json has no accuracy grid (python -m life_cycle_curve.game accuracy)")
    if o.get("summary_error"):
        problems.append(f"game.json carries a summary error: {o['summary_error']} "
                        "(the summaries must be rebuilt: --cache-only --force)")
    runs = o.get("runs") or {}
    absent = [name for name in grid_names() if name not in runs or "metrics" not in runs[name]]
    if absent:
        problems.append(f"game.json: {s(len(absent))} money runs missing or not measured ({', '.join(absent[:6])}"
                        f"{'…' if len(absent) > 6 else ''}; python -m life_cycle_curve.game money)")
    if (o.get("cost") or {}).get(TOTAL) is None:
        problems.append("game.json: no cost total (a half grid; python -m life_cycle_curve.game money)")
    a = _json(output / "analysis.json")
    expected_code = analysis.code_digest() if analysis_code is None else analysis_code
    if a is None:
        problems.append(f"no {output / 'analysis.json'} (python analysis.py)")
    else:
        if a.get("code") != expected_code:
            problems.append("analysis.json not written with today's analysis.py (python analysis.py)")
        if a.get("scale") != setup.scale:
            problems.append(f"analysis.json is at scale {a.get('scale')}")
    k = _json(output / "calibration.json")
    if k is None:
        problems.append(f"no {output / 'calibration.json'} (python -m life_cycle_curve.game money)")
    sh = _json(output / story.SCENE_NAME)
    if sh is None:
        problems.append(f"no {output / story.SCENE_NAME} (python -m life_cycle_curve.story)")
    else:
        # The scene's freshness is checked like the other measurements: an old record prints another scene (or an
        # old reading of the curve) and the story article quotes it
        if sh.get("code") != story.code_digest():
            problems.append(f"{story.SCENE_NAME} not written with today's story.py / metrics.py "
                            "(python -m life_cycle_curve.story)")
        if sh.get("scale") != setup.scale:
            problems.append(f"{story.SCENE_NAME} is at scale {sh.get('scale')} (expected {setup.scale})")
        if sh.get("version") != story.VERSION:
            problems.append(f"{story.SCENE_NAME} version {sh.get('version')} "
                            f"(expected {story.VERSION})")
    if problems and not draft:
        raise Missing(*problems)
    return ReportData(game=o, analysis=a, calibration=k, output=output, scale=setup.scale, draft=draft,
                      missing=problems, scene=sh)


# ---------------------------------------------------------------------------
# Shortcuts
# ---------------------------------------------------------------------------


def D(v: ReportData) -> dict:
    d = v.game.get("accuracy")
    if not d:
        raise Missing("the accuracy grid (python -m life_cycle_curve.game accuracy)")
    return d


def rows(v: ReportData) -> list:
    return D(v)["rows"]


def ROW(v: ReportData, path: int, season: str, arm: str) -> dict:
    for r in rows(v):
        if r["path"] == int(path) and r["season"] == season and r["arm"] == arm:
            return r
    raise Missing(f"no accuracy row: path {path} {season} {arm}")


def DET(v: ReportData, path: int, season: str) -> dict:
    a = D(v)["detail"].get(f"{int(path)}_{season}")
    if a is None:
        raise Missing(f"no accuracy breakdown: path {path} {season}")
    return a


def ARM(v: ReportData, path: int, season: str, arm: str) -> dict:
    k = DET(v, path, season)["arms"].get(arm)
    if k is None:
        raise Missing(f"no accuracy breakdown: path {path} {season} {arm}")
    return k


def RUN(v: ReportData, name: str) -> dict:
    r = (v.game.get("runs") or {}).get(name)
    if not r or "metrics" not in r:
        raise Missing(f"run {name}")
    return r


def OPT(v: ReportData, path: int, season: str, arm: str) -> dict:
    return RUN(v, game.run_name(int(path), constants.CONSUMER, season, arm))


def RULE(v: ReportData, path: int, season: str) -> dict:
    return RUN(v, game.run_name(int(path), constants.CONTROL, season))


def TOT(v: ReportData, path: int, arm: str) -> dict:
    t = ((v.game.get("totals") or {}).get(str(int(path))) or {}).get(arm)
    if t is None or "metrics" not in t:
        raise Missing(f"total path {path} {arm}")
    return t


def raw_contribution(v: ReportData, path: int, season: str, arm: str) -> float:
    """The arm's (path, season) contribution, **raw TRY** (unrounded). `totals` if `season == TOTAL`.

    Lumoda's metrics are **keyed by season**: if a single season is asked for that block's contribution is read
    (the old code said `r["metrics"]["contribution"]` and raised `KeyError` on the real record — round 4's live
    trap)."""
    if season == TOTAL:
        return float(TOT(v, path, arm)["metrics"]["contribution"])
    if arm == LUMODA:
        blocks = RUN(v, game.run_name(int(path), LUMODA))["metrics"]
        if season not in blocks:
            raise Missing(f"Lumoda run path {path}: no {season} metrics block "
                          f"(the record's seasons: {', '.join(sorted(blocks))})")
        return float(blocks[season]["contribution"])
    r = RULE(v, path, season) if arm == constants.CONTROL else OPT(v, path, season, arm)
    return float(r["metrics"]["contribution"])


def contribution_mtry(v: ReportData, path: int, season: str, arm: str) -> float:
    """The arm's (path, season) contribution, TRY m (`raw_contribution` in millions)."""
    return mtry(raw_contribution(v, path, season, arm))


def raw_side(v: ReportData, path: int, season: str, arm: str) -> float:
    """The arm's non-test option revenue gap, **raw TRY** (SIDE EFFECTS; not in the headline)."""
    if season == TOTAL:
        return float(TOT(v, path, arm)["side_effects"]["revenue_gap_non_test"])
    r = RULE(v, path, season) if arm == constants.CONTROL else OPT(v, path, season, arm)
    return float(r["side_effects"]["revenue_gap_non_test"])


def side_mtry(v: ReportData, path: int, season: str, arm: str) -> float:
    """The arm's non-test option revenue gap, TRY m (SIDE EFFECTS; not in the headline)."""
    if season == TOTAL:
        return mtry(TOT(v, path, arm)["side_effects"]["revenue_gap_non_test"])
    r = RULE(v, path, season) if arm == constants.CONTROL else OPT(v, path, season, arm)
    return mtry(r["side_effects"]["revenue_gap_non_test"])


def median(values: list[float], decimals: int = 2) -> float:
    """The median of the printed values (each rounded to its printed place first)."""
    return rnd(statistics.median([rnd(x, decimals) for x in values]), decimals)


# ---------------------------------------------------------------------------
# DISCOVERY
# ---------------------------------------------------------------------------


def _analysis(v: ReportData) -> dict:
    if v.analysis is None:
        raise Missing("analysis.json (python analysis.py)")
    return v.analysis


def discovery_section(v: ReportData, checks: list) -> None:
    a = _analysis(v)
    print(f"From the published data (path {s(a['path'])}, source: {a['source']}); the record table is the "
          "output of `markdown_calendar.learning.life_cycle_records` (in-stock days only, day character divided "
          "out), the raw table the raw gross sales of the same cell × week including the out-of-stock days.")

    sub("record table")
    headers = ["season", "rows", "cells", "options", "stores", "subcats", "latest week", "in-stock days",
               "adjusted sales", "raw rows", "raw ÷ records"]
    out = []
    for season in v.seasons:
        k, h = a["seasons"][season]["records"], a["seasons"][season]["raw"]
        share = ratio(h["rows"], k["rows"])
        out.append([season, s(int(k["rows"])), s(int(k["cells"])), s(int(k["options"])),
                    s(int(k["stores"])), s(int(k["subcategories"])), s(int(k["max_week"])),
                    s(k["in_stock_days"]), s(k["adjusted_sales"]), s(int(h["rows"])), ratio3(share)])
        check(checks, "DISCOVERY/records·subcategory rows sum", f"{season}: Σ subcategory rows = record rows",
              sum(x["rows"] for x in k["sub"].values()) == k["rows"])
        check(checks, "DISCOVERY/records·subcategory in-stock days sum",
              f"{season}: Σ subcategory in-stock days = record in-stock days",
              close(sum(x["in_stock_days"] for x in k["sub"].values()), k["in_stock_days"]))
        check(checks, "DISCOVERY/records·subcategory sales sum",
              f"{season}: Σ subcategory adjusted sales = record total",
              close(sum(x["adjusted_sales"] for x in k["sub"].values()), k["adjusted_sales"]))
        check(checks, "DISCOVERY/records·subcategory count", f"{season}: subcategory count = breakdown rows",
              k["subcategories"] == len(k["sub"]))
        check(checks, "DISCOVERY/records·cells fewer than rows", f"{season}: cells ≤ rows (cell × week)",
              k["cells"] <= k["rows"])
        check(checks, "DISCOVERY/records·options and stores fewer than cells",
              f"{season}: the option and store counts do not exceed the cell count",
              k["options"] <= k["cells"] and k["stores"] <= k["cells"])
    table(headers, out)

    sub("subcategory breakdown (record table)")
    headers = ["season", "subcategory", "rows", "row share", "in-stock days", "in-stock day share",
               "adjusted sales"]
    out = []
    for season in v.seasons:
        k = a["seasons"][season]["records"]
        shares = []
        # canonical (Turkish) label order: the Turkish report sorts the Turkish labels
        for name in ordering.sort_values(k["sub"], "subcategory"):
            x = k["sub"][name]
            p = ratio(x["rows"], k["rows"])
            shares.append(p)
            out.append([season, name, s(int(x["rows"])), pct_of(p), s(x["in_stock_days"]),
                        pct_of(ratio(x["in_stock_days"], k["in_stock_days"])), s(x["adjusted_sales"])])
        check(checks, "DISCOVERY/records·row shares sum", f"{season}: Σ subcategory row share = 1",
              close(sum(shares), 1.0, rtol=1e-6))
    table(headers, out)

    sub("sibling stockout exposure")
    print("  Siblings = the other options **in the same store**, of the same subcategory and the same price "
          "segment (`exposure.sibling_set`; substitution happens within a store, so the set separates stores "
          "too). Exposure: the out-of-stock day share weighted by the sibling's in-stock-day rate in the base "
          "window (0–1; unmeasurable NaN). CONTINUITY siblings are in the set and are counted separately as well.")
    headers = ["season", "rows", "unmeasurable", "unmeas. share", "mean", "p10", "p50", "p90",
               "bin edges", "sibling mean", "CONTINUITY mean", "rows without siblings"]
    out = []
    for season in v.seasons:
        m = a["seasons"][season]["exposure"]
        edges = " · ".join(ratio3(x) for x in m["bin_edges"])
        out.append([season, s(int(m["rows"])), s(int(m["unmeasurable"])), pct_of(m["unmeasurable_share"]),
                    ratio3(m["mean"]), ratio3(m["p10"]), ratio3(m["p50"]), ratio3(m["p90"]), edges,
                    ratio3(m["siblings_mean"]), ratio3(m["continuity_mean"]),
                    s(int(m["rows_without_siblings"]))])
        check(checks, "DISCOVERY/exposure·rows equal the records", f"{season}: exposure rows = record rows",
              m["rows"] == a["seasons"][season]["records"]["rows"])
        check(checks, "DISCOVERY/exposure·unmeasurable share from printed values",
              f"{season}: unmeasurable share = unmeasurable ÷ rows",
              close(m["unmeasurable_share"], m["unmeasurable"] / m["rows"]))
        check(checks, "DISCOVERY/exposure·percentiles ordered", f"{season}: p10 ≤ p50 ≤ p90",
              m["p10"] <= m["p50"] <= m["p90"])
        check(checks, "DISCOVERY/exposure·bin edges increasing", f"{season}: the bin edges increase",
              list(m["bin_edges"]) == sorted(m["bin_edges"]))
        check(checks, "DISCOVERY/exposure·range", f"{season}: 0 ≤ mean ≤ 1 and p90 ≤ 1",
              0.0 <= m["mean"] <= 1.0 and m["p90"] <= 1.0)
        check(checks, "DISCOVERY/exposure·CONTINUITY a subset of siblings",
              f"{season}: CONTINUITY sibling mean ≤ sibling mean",
              m["continuity_mean"] <= m["siblings_mean"])
        check(checks, "DISCOVERY/exposure·bin count", f"{season}: bin edge count = bins − 1",
              len(m["bin_edges"]) == constants.EXPOSURE_BINS - 1)
        check(checks, "DISCOVERY/exposure·rows without siblings below rows",
              f"{season}: the count of rows without siblings does not exceed the total rows",
              0 <= m["rows_without_siblings"] <= m["rows"])
    table(headers, out)

    sub("rows of the exposure bins (E2a uses the lowest bin)")
    headers = ["season"] + [f"bin {s(i)}" for i in range(constants.EXPOSURE_BINS)] + ["unmeasurable (−1)",
                                                                                      "total"]
    out = []
    for season in v.seasons:
        m = a["seasons"][season]["exposure"]
        d = m["bin_rows"]
        cells = [int(d[str(i)]) for i in range(constants.EXPOSURE_BINS)]
        out.append([season] + [s(x) for x in cells] + [s(int(d["-1"])), s(sum(d.values()))])
        check(checks, "DISCOVERY/exposure·bin rows sum", f"{season}: Σ bin rows = exposure rows",
              sum(int(x) for x in d.values()) == m["rows"])
        check(checks, "DISCOVERY/exposure·unmeasurable bin −1", f"{season}: bin −1 = unmeasurable",
              int(d["-1"]) == m["unmeasurable"])
    table(headers, out)

    sub("records the grid saw (every path; `game.json` curve input)")
    headers = ["path", "season", "record rows", "cells", "raw rows", "exposure mean", "unmeasurable share"]
    out = []
    for path in v.paths:
        for season in v.seasons:
            g = DET(v, path, season)["input"]
            if g is None:
                raise Missing(f"no curve input: path {path} {season} (the accuracy grid ran from the cache)")
            out.append([s(int(path)), season, s(int(g["record_rows"])), s(int(g["cells"])),
                        s(int(g["raw_rows"])), ratio3(g["exposure_mean"]),
                        pct_of(g["exposure_nan_share"])])
            if int(path) == a["path"]:
                k = a["seasons"][season]
                check(checks, "DISCOVERY/cross·record rows", f"{season}: analysis.json = game.json record rows",
                      k["records"]["rows"] == g["record_rows"])
                check(checks, "DISCOVERY/cross·cells", f"{season}: analysis.json = game.json cell count",
                      k["records"]["cells"] == g["cells"])
                check(checks, "DISCOVERY/cross·raw rows", f"{season}: analysis.json = game.json raw rows",
                      k["raw"]["rows"] == g["raw_rows"])
                check(checks, "DISCOVERY/cross·exposure mean",
                      f"{season}: analysis.json = game.json exposure mean",
                      close(k["exposure"]["mean"], g["exposure_mean"], rtol=1e-6))
                check(checks, "DISCOVERY/cross·learnt identity",
                      f"{season}: analysis.json = game.json `Learnt` content identity",
                      k["learnt"] == g["learnt"])
                check(checks, "DISCOVERY/cross·unmeasurable share",
                      f"{season}: analysis.json = game.json unmeasurable share",
                      close(k["exposure"]["unmeasurable_share"], g["exposure_nan_share"], rtol=1e-6))
    table(headers, out)

    sub("the hidden truth's measurement coverage (referee; cell-days dropped from the measurement)")
    headers = ["path", "season", "measured cell-days", "dropped", "store closed", "before launch", "dropped share"]
    out = []
    for path in v.paths:
        for season in v.seasons:
            h = DET(v, path, season)["referee_info"]
            share = ratio(h["dropped_cell_days"], h["measured_cell_days"])
            out.append([s(int(path)), season, s(int(h["measured_cell_days"])), s(int(h["dropped_cell_days"])),
                        s(int(h["closed_cell_days"])), s(int(h["pre_launch_cell_days"])), pct_of(share)])
            check(checks, "DISCOVERY/referee·dropped cell-days sum",
                  f"path {path} {season}: dropped = store closed + before launch",
                  h["dropped_cell_days"] == h["closed_cell_days"] + h["pre_launch_cell_days"])
            check(checks, "DISCOVERY/referee·measured above dropped", f"path {path} {season}: measured > dropped",
                  h["measured_cell_days"] > h["dropped_cell_days"])
            check(checks, "DISCOVERY/referee·season label", f"path {path} {season}: the referee record is this season's",
                  h["season"] == season)
    table(headers, out)

    sub("the demand the phase ÷ window rule sees (λ0 share)")
    print("  The rule was derived from the diagnosis note's AW24 decision day and applied to SS25 **without being "
          "measured**; the shares below measure it. \"empty window\" is the number of groups with no demand at "
          "all in their window (such a group does not enter the pooled ratio). Note: this is a group **count**; "
          "the pooled ratio is λ0-weighted, so the weight share of the excluded groups may be smaller or larger "
          "and the record does not carry that share.")
    headers = ["path", "season", "groups", "λ0", "window share", "phase 1 share", "phase 2 share",
               "sum of the three shares", "empty window", "latest week"]
    out = []
    for path in v.paths:
        for season in v.seasons:
            p = DET(v, path, season)["window_weight"]
            share_sum = rnd(p["window_share"], 4) + rnd(p["phase1_share"], 4) + rnd(p["phase2_share"], 4)
            out.append([s(int(path)), season, s(int(p["group_count"])), s(p["lam0"]),
                        pct_of(p["window_share"]), pct_of(p["phase1_share"]), pct_of(p["phase2_share"]),
                        pct_of(share_sum), s(int(p["empty_window"])), s(int(p["last_week_max"]))])
            check(checks, "DISCOVERY/window·shares sum below 1",
                  f"path {path} {season}: window + phase 1 + phase 2 share ≤ 1", share_sum <= 1.0)
            check(checks, "DISCOVERY/window·λ0 equals the accuracy row",
                  f"path {path} {season}: window λ0 = the accuracy row's λ0",
                  close(p["lam0"], ROW(v, path, season, "E1")["lam0"], rtol=1e-9))
            # A group with an empty window does not enter the pooled ratio: its count is printed, and if its share
            # is material the report falls (requiring zero would be too strict for a diagnostic number). The
            # bound is a **group** share, not the λ0 share dropped from the pool: `window_weight` counts groups and
            # does not carry the excluded groups' weight (printing it would need touching `metrics`).
            empty_share = ratio(p["empty_window"], p["group_count"])
            check(checks, "DISCOVERY/window·empty-window share immaterial",
                  f"path {path} {season}: the share of **groups** with no demand in their window {pct_of(empty_share)} "
                  "< 5%; this is a group share, NOT the λ0 share dropped from the pooled ratio (the record does not "
                  "carry that share)",
                  empty_share is not None and empty_share < 0.05)
            check(checks, "DISCOVERY/window·group count", f"path {path} {season}: there are measured groups",
                  int(p["group_count"]) > 0)
    table(headers, out)


# ---------------------------------------------------------------------------
# ACCURACY
# ---------------------------------------------------------------------------

# Measure → (label, direction: True = smaller is better)
MEASURE_COLUMNS = (("wape", "WAPE", True), ("symmetric_wape", "symmetric WAPE", True))


def _measure_row(r: dict) -> list[str]:
    return [ratio3(r["wape"]), ratio3(r["symmetric_wape"]), ratio3(r["bias_phase1"]),
            ratio3(r["bias_phase2"]), ratio3(r["tail_mean_abs"]), ratio3(r["tail_median"]),
            s(int(r["tail_n"])), ratio3(r["coverage"])]


# The **single** source of truth for "the best arm per measure": (field, label, by distance from 1).
# `accuracy_section` builds the table from it, `_best_arms` the LIMITS item; the sentence's labels come from here
# too, so the label–arm pairing cannot slip even if the order changes (round 2 finding 2).
#  (field, **plain** label, whether the best is chosen by distance from 1). The label is plain: "closest to 1" is
#  a **selection rule** and is added only to the selection table's heading (`_choice_label`). The `path median`
#  table makes no selection, it prints a plain median; in that heading "closest to 1" made the median read as
#  "the median of the distances from 1" (round 5 handover).
BEST_CRITERIA = (("wape", "WAPE", False), ("symmetric_wape", "symmetric WAPE", False),
                 ("bias_phase2", "phase 2 bias", True),
                 ("tail_mean_abs", "tail mean |c÷t−1|", False))


def _choice_label(label: str, distance: bool) -> str:
    """The selection table's measure label: for a measure chosen by distance from 1 the selection rule is written too."""
    return f"{label} (closest to 1)" if distance else label

MEASURE_HEADINGS = ["WAPE", "symmetric WAPE", "phase 1 bias", "phase 2 bias",
                    "tail mean |c÷t−1|", "tail median", "tail n", "coverage"]


def _row_checks(v: ReportData, checks: list, path: int, season: str, arm: str) -> None:
    """The internal consistency of an accuracy row (it runs on every row: one kind, many instances)."""
    r = ROW(v, path, season, arm)
    label = f"path {path} {season} {arm}"
    check(checks, "ACCURACY/row·coverage full", f"{label}: measured weight share = 1",
          close(r["coverage"], 1.0, rtol=1e-9))
    check(checks, "ACCURACY/row·phase 1 bias from printed values",
          f"{label}: phase 1 bias = printed forecast ÷ printed actual (within the rounding band)",
          ratio_holds(r["bias_phase1"], r["phase1_forecast"], r["phase1_actual"]))
    check(checks, "ACCURACY/row·phase 2 bias from printed values",
          f"{label}: phase 2 bias = printed forecast ÷ printed actual (within the rounding band)",
          ratio_holds(r["bias_phase2"], r["phase2_forecast"], r["phase2_actual"]))
    check(checks, "ACCURACY/row·measures not negative", f"{label}: WAPE and symmetric WAPE ≥ 0",
          r["wape"] >= 0 and r["symmetric_wape"] >= 0)
    check(checks, "ACCURACY/row·curve length ordered",
          f"{label}: shortest ≤ median ≤ longest curve last week",
          r["last_week_min"] <= r["last_week_median"] <= r["last_week_max"])
    check(checks, "ACCURACY/row·curve groups exist", f"{label}: curve group count > 0",
          int(r["curve_group_count"]) > 0)
    check(checks, "ACCURACY/row·sweep label", f"{label}: the `base_arm` name and options agree with the arm label",
          (r["base_arm"], r["bin_count"], r["threshold"]) == (
              (lambda c: (c[0], c[1].get("bin_count"), c[1].get("threshold")))(game.resolve_arm(arm))))


def _arm_breakdown_checks(v: ReportData, checks: list, path: int, season: str, arm: str) -> None:
    k = ARM(v, path, season, arm)
    label = f"path {path} {season} {arm}"
    sub_ = k["sub"]
    check(checks, "ACCURACY/breakdown·subcategory λ0 sum", f"{label}: Σ subcategory λ0 = the set's λ0",
          close(sum(x["lam0"] for x in sub_.values()), k["lam0"], rtol=1e-9))
    check(checks, "ACCURACY/breakdown·subcategory weight sum", f"{label}: Σ subcategory weight = 1",
          close(sum(x["weight"] for x in sub_.values()), 1.0, rtol=1e-9))
    check(checks, "ACCURACY/breakdown·subcategory weight positive", f"{label}: every subcategory's weight > 0",
          all(x["weight"] > 0 for x in sub_.values()))
    check(checks, "ACCURACY/breakdown·WAPE weighted mean",
          f"{label}: pooled WAPE = Σ weight × subcategory WAPE (exact, as the coverage is 1)",
          close(sum(x["weight"] * x["wape"] for x in sub_.values()), k["wape"], rtol=1e-9))
    check(checks, "ACCURACY/breakdown·symmetric WAPE weighted mean",
          f"{label}: pooled symmetric WAPE = Σ weight × subcategory symmetric WAPE",
          close(sum(x["weight"] * x["symmetric_wape"] for x in sub_.values()), k["symmetric_wape"],
                rtol=1e-9))
    check(checks, "ACCURACY/breakdown·weekly weight share sum", f"{label}: Σ weekly weight share = 1",
          close(sum(x["weight_share"] for x in k["weekly"].values()), 1.0, rtol=1e-9))
    tail = k["tail"]
    late = {h: x for h, x in k["weekly"].items() if int(h) >= int(tail["start"])}
    check(checks, "ACCURACY/breakdown·tail weight share", f"{label}: tail share = Σ late week share",
          close(tail.get("weight_share"), sum(x["weight_share"] for x in late.values()), rtol=1e-9))
    check(checks, "ACCURACY/breakdown·tail n", f"{label}: tail n = Σ late week n",
          int(tail["n"]) == sum(int(x["n"]) for x in late.values()))
    check(checks, "ACCURACY/breakdown·tail start", f"{label}: the tail week equals the constant",
          int(tail["start"]) == metrics.TAIL_WEEK)
    check(checks, "ACCURACY/breakdown·row equals breakdown", f"{label}: the row's WAPE is the breakdown's WAPE",
          close(ROW(v, path, season, arm)["wape"], k["wape"]))
    check(checks, "ACCURACY/breakdown·phase bias equals breakdown",
          f"{label}: the row's phase 2 bias is the breakdown's `trend_bias`",
          close(ROW(v, path, season, arm)["bias_phase2"], k["trend_bias"]["phase2"]))


def _best(v: ReportData, path: int, season: str, arms, field_: str,
          distance_from_one: bool = False) -> tuple[list[str], float]:
    """The best arm(s) among the printed values. The error measures (WAPE, tail) are "smaller is better";
    **bias** is better near 1 (`distance_from_one`): the smallest bias would reward an under-forecasting arm
    (E0's phase 2 bias is far below 1 and that is no success).

    **Arms equal at the printed place are not separated** and all are returned. Sorting by the raw value would
    build an order the printed numbers cannot show: in the measured AW24 WAPE E2a is 0.233908 and E2b 0.234169,
    both printed **0.234** — the sentence "E2a's WAPE is the lowest" could not be checked from the report's own
    table. If the measure does not separate two arms the report does not either."""
    pairs = [(arm, rnd(ROW(v, path, season, arm)[field_], 3)) for arm in arms]
    # The measure is at the printed place too: `abs(0.9 − 1)` and `abs(1.1 − 1)` differ in the last bits in
    # floating point, yet both print 0.100 and are equally far from 1
    measure = (lambda d: rnd(abs(d - 1.0), 3)) if distance_from_one else (lambda d: d)
    best = min(measure(d) for _k, d in pairs)
    equal = [(arm, d) for arm, d in pairs if measure(d) == best]
    # The values are a list too: two **different** values can be equally far from 1 (0.900 and 1.100). Printing a
    # single value would make a cell where the main table shows another number for the other arm (round 4).
    return [arm for arm, _d in equal], [d for _k, d in equal]


def reading_sentence(choice: list[tuple[str, str]]) -> str:
    """A cell's reading sentence. `choice`: `(measure label, best arm)` pairs in `BEST_CRITERIA` order. **Not a
    fixed text:** if the best of the four measures is the same arm the report says so; if they differ it says the
    order changes with the measure. In neither case is a single superiority row built.

    The labels come from **inside** the pair, not from the position: even if the order of `BEST_CRITERIA` changes
    "WAPE → …" cannot be tied to the wrong arm (round 2 finding 2).

    Why it is derived: "the order changes with the measure" is true for today's measurement but it is a
    **finding**; printed independently of the numbers it would have the same flaw as a check that cannot fail
    (K-A)."""
    arms = [k for _e, k in choice]
    body_ = ("Best arm per measure: "
             + " · ".join(f"{label} → {arm}" for label, arm in choice) + ". ")
    # A tie ("E2a = E2b") is NOT agreement: that measure does not separate the two arms
    if len(set(arms)) == 1 and " = " not in arms[0]:
        return body_ + (f"In this cell the best of all four measures is the same arm ({arms[0]}): here the measures "
                        "put them in the same order. The report still builds no single superiority row — the "
                        "order may change with the measure and may be changing in the other cells; the columns "
                        "are read together.")
    return body_ + ("The order changes with the measure, so the report builds no single order; "
                    "the columns are read together.")


def accuracy_section(v: ReportData, checks: list) -> None:
    d = D(v)
    print(f"Accuracy grid: {s(len(d['paths']))} paths × {s(len(d['seasons']))} seasons × "
          f"{s(len(d['arms']))} arms = {s(len(d['rows']))} rows; waves **pooled** (F3), the unit of "
          "measurement the (subcategory × wave) group, the weight the hidden truth's λ0.")
    print("  WAPE = Σ w·|c÷t − 1| ÷ Σ w (asymmetric: over-forecasting is unbounded, under-forecasting at most 1), "
          "symmetric WAPE = Σ w·|log(c÷t)| ÷ Σ w (k times over and k times under are equal). "
          "The two columns are read **together**; no arm order is built on a single measure.")
    check(checks, "ACCURACY/grid·row count", "row count = paths × seasons × arms",
          len(d["rows"]) == len(d["paths"]) * len(d["seasons"]) * len(d["arms"]))
    check(checks, "ACCURACY/grid·row set unique", "every (path, season, arm) once",
          len({(r["path"], r["season"], r["arm"]) for r in d["rows"]}) == len(d["rows"]))
    check(checks, "ACCURACY/grid·arm set", "the grid's arms are `game.ACCURACY_ARMS`",
          tuple(d["arms"]) == tuple(game.ACCURACY_ARMS))
    check(checks, "ACCURACY/grid·path set", "the grid's paths are `constants.PATHS`",
          tuple(d["paths"]) == tuple(int(x) for x in constants.PATHS))
    check(checks, "ACCURACY/grid·season set", "the grid's seasons are the test seasons",
          tuple(d["seasons"]) == tuple(SEASONS))
    check(checks, "ACCURACY/grid·scale", "the accuracy block is at the report's scale", d["scale"] == v.scale)

    for season in v.seasons:
        sub(f"arm × measure — {SEASON_LABELS[season]}, path {s(MAIN_PATH)} (waves pooled)")
        out = []
        for arm in ARMS:
            r = ROW(v, MAIN_PATH, season, arm)
            out.append([arm, ARM_DESCRIPTIONS[arm]] + _measure_row(r))
        table(["arm", "what it does"] + MEASURE_HEADINGS, out)

        sub(f"best arm per measure — {SEASON_LABELS[season]}, path {s(MAIN_PATH)}")
        bests = []
        for field_, label, distance in BEST_CRITERIA:
            arm, val = _best(v, MAIN_PATH, season, [k for k in ARMS if k != "E3"], field_, distance)
            bests.append([_choice_label(label, distance), " = ".join(arm),
                          " = ".join(ratio3(x) for x in val)])
        table(["measure", "best arm (E3 excluded)", "value"], bests)
        if any(" = " in x[1] for x in bests):
            print("  The cells with an equals sign (`=`) are **not distinguished** at the printed place: that measure "
                  "does not separate those two arms, and the report does not either. The value column gives each "
                  "arm's own value; in the bias two values are equal because they are **equally far** from 1 (e.g. "
                  "0.900 = 1.100), not because their values are the same.")
        print("  " + reading_sentence([(label, arm) for label, arm, _d in bests]))

    sub("the oracle (E3) is error-free")
    out = []
    for path in v.paths:
        for season in v.seasons:
            r = ROW(v, path, season, "E3")
            out.append([s(int(path)), season, ratio3(r["wape"]), ratio3(r["symmetric_wape"]),
                        ratio3(r["bias_phase1"]), ratio3(r["bias_phase2"])])
            label = f"path {path} {season}"
            check(checks, "ACCURACY/oracle·WAPE zero", f"{label}: E3 WAPE = 0 and symmetric WAPE = 0",
                  rnd(r["wape"], 3) == 0.0 and rnd(r["symmetric_wape"], 3) == 0.0)
            check(checks, "ACCURACY/oracle·bias one", f"{label}: E3 phase biases = 1",
                  rnd(r["bias_phase1"], 3) == 1.0 and rnd(r["bias_phase2"], 3) == 1.0)
            check(checks, "ACCURACY/oracle·forecast equals actual", f"{label}: E3 forecast = actual",
                  close(r["phase1_forecast"], r["phase1_actual"], rtol=1e-9)
                  and close(r["phase2_forecast"], r["phase2_actual"], rtol=1e-9))
    table(["path", "season", "WAPE", "symmetric WAPE", "phase 1 bias", "phase 2 bias"], out)

    sub("the truth's phase ÷ window ratio does not depend on the arm (the same in every arm in the same cell)")
    print("  The table prints the shared value; the arms' own actual ratios are **not printed**, because they are "
          f"all the same. The claim \"the same in every arm\" is therefore tested by a conservation check "
          f"(`ACCURACY/actual·same across arms`, {s(len(v.paths) * len(v.seasons) * (len(D(v)['arms']) - 1))} "
          "instances) — the reader takes it from that check, not from the report's lines.")
    out = []
    for season in v.seasons:
        r = ROW(v, MAIN_PATH, season, "E1")
        out.append([season, ratio3(r["phase1_actual"]), ratio3(r["phase2_actual"]), s(r["lam0"])])
        for path in v.paths:
            base = ROW(v, path, season, ARMS[0])
            # The base arm itself is NOT in the loop: a comparison with itself holds by construction
            for arm in [a for a in d["arms"] if a != ARMS[0]]:
                o = ROW(v, path, season, arm)
                check(checks, "ACCURACY/actual·same across arms",
                      f"path {path} {season} {arm}: the actual phase ratios are {ARMS[0]}'s",
                      close(o["phase1_actual"], base["phase1_actual"], rtol=1e-9)
                      and close(o["phase2_actual"], base["phase2_actual"], rtol=1e-9))
                check(checks, "ACCURACY/actual·λ0 same across arms",
                      f"path {path} {season} {arm}: λ0 is {ARMS[0]}'s",
                      close(o["lam0"], base["lam0"], rtol=1e-9))
    table(["season", "actual phase 1 ÷ window", "actual phase 2 ÷ window", "λ0"], out)

    sub("gap to E1 (from two printed values; path 0)")
    headers = ["season", "arm", "WAPE gap", "symmetric WAPE gap", "phase 2 bias gap",
               "tail gap"]
    out = []
    for season in v.seasons:
        e1 = ROW(v, MAIN_PATH, season, "E1")
        for arm in ("E0", "E2a", "E2b", "E3"):
            o = ROW(v, MAIN_PATH, season, arm)
            gaps = [diff(e1[a], o[a], 3) for a in ("wape", "symmetric_wape", "bias_phase2",
                                                   "tail_mean_abs")]
            out.append([season, f"{arm} − E1"] + [signed(x, 3) for x in gaps])
    table(headers, out)

    for season in v.seasons:
        sub(f"arm × subcategory — {SEASON_LABELS[season]}, path {s(MAIN_PATH)} (waves pooled)")
        # canonical (Turkish) label order: the Turkish report sorts the Turkish labels
        subs = ordering.sort_values(ARM(v, MAIN_PATH, season, "E1")["sub"], "subcategory")
        headers = ["subcategory", "λ0 weight"] + [f"{k} WAPE | sym." for k in ARMS]
        out = []
        for name in subs:
            line = [name, pct_of(ARM(v, MAIN_PATH, season, "E1")["sub"][name]["weight"])]
            for arm in ARMS:
                x = ARM(v, MAIN_PATH, season, arm)["sub"][name]
                line.append(f"{ratio3(x['wape'])} | {ratio3(x['symmetric_wape'])}")
            out.append(line)
        table(headers, out)
        check(checks, "ACCURACY/breakdown·subcategory set same across arms",
              f"{season}: the same subcategory set in every arm",
              all(ordering.sort_values(ARM(v, MAIN_PATH, season, k)["sub"], "subcategory") == subs
                  for k in d["arms"]))
        a = _analysis(v)
        check(checks, "ACCURACY/breakdown·subcategory count equals the analysis",
              f"{season}: the measured subcategory count is the discovery record table's count",
              len(subs) == a["seasons"][season]["records"]["subcategories"])

        sub(f"phase 2 bias × subcategory — {SEASON_LABELS[season]}, path {s(MAIN_PATH)}")
        out = []
        for name in subs:
            line = [name]
            for arm in ARMS:
                x = ARM(v, MAIN_PATH, season, arm)["sub"][name]
                line.append(ratio3(x["trend_bias"]["phase2"]))
                check(checks, "ACCURACY/breakdown·subcategory phase 2 bias from printed values",
                      f"{season} {arm} {name}: phase 2 bias = printed forecast ÷ printed actual",
                      ratio_holds(x["trend_bias"]["phase2"], x["phase2_window"]["forecast"],
                                  x["phase2_window"]["actual"]))
            out.append(line)
        table(["subcategory"] + list(ARMS), out)

    # The five paths' values are printed too: if the heading says "from the printed path values" those values
    # must be in the report (round 5, reader item 2). One table per measure; a 20-column table would not read.
    for field_, label, _distance in BEST_CRITERIA:
        sub(f"path median — {label} (the median from the five printed path values)")
        headers = ["season", "arm"] + [f"path {s(int(p))}" for p in v.paths] + ["path median"]
        out = []
        for season in v.seasons:
            for arm in ARMS:
                values = [ROW(v, p, season, arm)[field_] for p in v.paths]
                out.append([season, arm] + [ratio3(x) for x in values]
                           + [ratio3(median(values, 3))])
        table(headers, out)

    sub("ablation (R1: the two dropped regression forms, as separate arms) and the E2a sweep "
        "(R3: the default does not change)")
    out = []
    for season in v.seasons:
        for arm in (*ABLATIONS, *SWEEP):
            r = ROW(v, MAIN_PATH, season, arm)
            out.append([season, arm, s(r["bin_count"]) if r["bin_count"] else "—",
                        s(r["threshold"]) if r["threshold"] else "—", ratio3(r["wape"]),
                        ratio3(r["symmetric_wape"]), ratio3(r["bias_phase2"]),
                        signed(diff(ROW(v, MAIN_PATH, season, "E1")["wape"], r["wape"], 3), 3)])
    table(["season", "arm", "bins", "threshold", "WAPE", "symmetric WAPE", "phase 2 bias",
           "WAPE − E1"], out)
    for season in v.seasons:
        check(checks, "ACCURACY/sweep·default cell equals E2a",
              f"{season}: E2a = E2a_b{s(constants.EXPOSURE_BINS)}_t{s(constants.EXPOSURE_THRESHOLD)}",
              close(ROW(v, MAIN_PATH, season, "E2a")["wape"],
                    ROW(v, MAIN_PATH, season,
                        game.sweep_label(constants.EXPOSURE_BINS, constants.EXPOSURE_THRESHOLD))["wape"],
                    rtol=1e-12))
        check(checks, "ACCURACY/sweep·cell set",
              f"{season}: every cell of the sweep is in the grid ({', '.join(SWEEP)})",
              set(SWEEP) <= set(d["arms"]) and set(ABLATIONS) <= set(d["arms"]))

    for path in v.paths:
        for season in v.seasons:
            for arm in d["arms"]:
                _row_checks(v, checks, path, season, arm)
            for arm in ARMS:
                _arm_breakdown_checks(v, checks, path, season, arm)


# ---------------------------------------------------------------------------
# SCENE
# ---------------------------------------------------------------------------

# The allowed rounding windows for rebuilding the cell summary from the weeks. The weekly ratios are printed to
# three decimals (each shifts at most half a unit), the summary's own print adds another half unit: a mean
# (plain or day-weighted) shifts at most 0.0005 + 0.0005.
RATIO_MEAN_BAND = 0.001
# The window between the sum of the weekly units and the printed whole-number units: computed with
# `band(week count, 1)` (each weekly unit is printed to one decimal), plus the print of the sum as a whole number.
SCENE_UNIT_DECIMALS = 1
SCENE_MEASURE_HEADINGS = ["measure", "value"]
# Checks tied to the scene's **present shape** (round 1 review I4): on another scene they can legitimately fall,
# and when they fall `conservation()` raises so the whole report is not printed. Reason → (kinds, the reason's
# explanation); the list is printed **from the code**, because a list hand-written into the prose goes stale
# with the next kind.
SCENE_FRAGILE = {
    "a single out-of-stock week in phase 2": (
        ("SCENE/week·phase 2 weeks complete", "SCENE/week·E1 ratio the mean of the weeks"),
        "`story._measure` lays out only the open weeks, while the summary's `E1 ratio` is the mean of the whole "
        "range"),
    "cells printed from raw values diverging": (
        ("SCENE/week·week of the largest excess", "SCENE/week·weeks above from printed weeks"),
        "the record carries the raw argmax and the raw sign, the check builds the same result from the **printed** "
        "cells; in this scene they coincide"),
}
SCENE_FRAGILE_KINDS = tuple(t for kinds, _a in SCENE_FRAGILE.values() for t in kinds)


def _scene(v: ReportData) -> dict:
    if v.scene is None:
        raise Missing(f"{story.SCENE_NAME} (python -m life_cycle_curve.story)")
    return v.scene


def _closed(span) -> str:
    """Prints the half-open week range `[start, end)` as a closed range (`15–21`)."""
    return f"{s(int(span[0]))}–{s(int(span[1]) - 1)}"


def _end_phrase(value: float, summary: dict, field_: str = "excess") -> str:
    """A value's place in its set, **measured**: the qualifier comes from the code, not written by hand (compared
    with the printed median and ends, at the three-decimal ratio / one-decimal unit place).

    **Ties count** at an end (round 1 review m1): in the measured pool seven cells equal the largest excess, and
    "the set's largest" showed it as a strict maximum. That is exactly why `sort_candidates` breaks ties by units."""
    decimals = 3 if field_ == "excess" else SCENE_UNIT_DECIMALS
    d, median_, largest, smallest = (rnd(value, decimals), rnd(summary[f"median_{field_}"], decimals),
                                     rnd(summary[f"max_{field_}"], decimals),
                                     rnd(summary[f"min_{field_}"], decimals))
    for bound, n, word in ((largest, summary[f"max_{field_}_cells"], "largest"),
                           (smallest, summary[f"min_{field_}_cells"], "smallest")):
        if (d >= bound) if word == "largest" else (d <= bound):
            return (f"the set's {word}" if int(n) <= 1
                    else f"equal to the set's {word} ({s(int(n))} cells)")
    return direction(d - median_, "above the median", "below the median", "the median itself")


def _percentile_phrase(value: float, percentiles: dict) -> str:
    """The value's place against the printed percentiles (the names derive from the printed percentiles)."""
    ordered = sorted(percentiles.items(), key=lambda x: rnd(x[1], 3))
    above = [name for name, p in ordered if rnd(value, 3) >= rnd(p, 3)]
    if not above:
        return f"below percentile {s(int(ordered[0][0]))}"
    return f"at or above percentile {s(int(above[-1]))}"


def _scale_phrase(spread, candidate_gap) -> str:
    """The scale of the candidate order against the within-option spread, **measured** (C1's explanation).

    Five branches and each says a different result: no pair to order; the candidates equal at the printed place;
    the gap within the spread; the spread zero at the printed place; the gap above the spread. The ratio is always
    **the larger divided by the smaller**
    (re-review 1: the old sentence printed 0.009 ÷ 0.018 as "1 times") and the conclusion comes from the branch
    itself — the old sentence printed `the order is an option choice` in two branches, so the conclusion stayed
    the same even when the measurement changed it."""
    y = rnd(spread, 3)
    f = None if _none(candidate_gap) else rnd(candidate_gap, 3)
    if f is None:
        return ("the candidate list has no pair to order (a single row), so the order's scale is "
                "not measured")
    if f == 0:
        return (f"the gap is zero at the printed place ({ratio3(f)}): this pair's order comes from "
                "`sort_candidates`' tie-break (excess expected units), i.e. the order stays **within** the store "
                "difference — the order is an option choice, `sort_candidates` picks the cell")
    if f <= y:
        return (f"the spread is {s(ratio(y, f, 3, 3), 0)} times the gap: the order in the list stays **within** the "
                "spread between the same option's stores — the order is an option choice, "
                "`sort_candidates` picks the cell")
    if y == 0:
        return ("the within-option spread is zero at the printed place: in this scene the order comes entirely "
                "from the option difference, the store difference does not show at the printed place")
    return (f"the gap is {s(ratio(f, y, 3, 3), 0)} times the spread: the order in the list **exceeds** the "
            "within-option spread — in this scene the gap between the candidates is above the store difference")


def _lam0_phrase(scene: dict) -> str:
    """The phase 2 ÷ window division built from the λ0 rows and its divergence from the printed actual ratio (I2).

    If one of the printed denominators is zero the division **cannot be built**: then it says so. The old code
    wrote a None guard and did not use it, and the comparison `None > band` would raise `TypeError` (re-review
    6)."""
    common = ("The λ0 rows give the scene's **size** (the input of the unit count), not its ratio: "
              "the ratios are measured on λ0's **trend** component (`lam0_trend`), while λ0 is the demand "
              "itself (day character included). ")
    lam0_rate = ratio(scene["phase2_lam0"], scene["phase2_days"], 1, 0)
    window_rate = ratio(scene["window_lam0"], scene["window_days"], 1, 0)
    division = (f"({s(scene['phase2_lam0'], 1)} ÷ {s(scene['phase2_days'])}) ÷ "
                f"({s(scene['window_lam0'], 1)} ÷ {s(scene['window_days'])})")
    if _none(lam0_rate) or _none(window_rate) or not window_rate:
        return (common + f"In this scene that division — {division} — **cannot be built** from the printed values "
                "(a printed denominator is zero), so no comparison is made.")
    value = rnd(lam0_rate / window_rate, 3)
    divergence = abs(value - rnd(scene["actual_ratio"], 3))
    return (common + f"So the phase 2 ÷ window division built from the λ0 rows — {division} = "
            f"{ratio3(value)} — "
            + ("does **not give**" if divergence > RATIO_MEAN_BAND else "gives within the print window")
            + f" the printed actual ratio ({ratio3(scene['actual_ratio'])})"
            + f"; measured divergence {s(divergence, 4)}, print window {s(RATIO_MEAN_BAND, 3)}.")


def _pool_row(label: str, o: dict) -> list[str]:
    return [label, s(int(o["cells"])), s(int(o["options"])), s(int(o["stores"])),
            ratio3(o["min_excess"]), ratio3(o["median_excess"]), ratio3(o["max_excess"]),
            s(o["median_units"], SCENE_UNIT_DECIMALS)]


def _pool_checks(checks: list, label: str, o: dict) -> None:
    check(checks, "SCENE/location·pool ranges ordered",
          f"{label}: min ≤ median ≤ max (excess and units)",
          o["min_excess"] <= o["median_excess"] <= o["max_excess"]
          and o["min_units"] <= o["median_units"] <= o["max_units"])
    # A two-sided bound pinning what is counted (round 1 review m5): a measurement counting options instead of
    # cells falls here, the wave-sum identity let it pass.
    #
    # The bound's basis (re-review 5; the old comment said "it follows from the definition" and cited
    # `_scene_row` — that function checks **only the scene's own cell**, not the rest of the pool). The real
    # basis: the chart's cell is the (option × store × **wave**) triple, but `wave` is an option-level attribute in
    # `referee` (`opt["wave"]`), i.e. all of an option's cells are in the same wave and the (option, store) pair is
    # **unique** within an option. The upper bound `cells ≤ options × stores` comes from there; the lower bound
    # `stores ≤ cells` from every store having at least one cell. That is why it is tight in the option block
    # (24 ≤ 24 ≤ 24): there is one store per cell there.
    check(checks, "SCENE/location·cell count between options and stores",
          f"{label}: stores ≤ cells ≤ options × stores "
          f"({s(int(o['stores']))} ≤ {s(int(o['cells']))} ≤ "
          f"{s(int(o['options']) * int(o['stores']))})",
          int(o["stores"]) <= int(o["cells"]) <= int(o["options"]) * int(o["stores"]))


def scene_section(v: ReportData, checks: list) -> None:
    k = _scene(v)
    scene, candidates, weeks, location = k["scene"], k["candidates"], k["weeks"], k["location"]
    pool, waves, opt = location["pool"], location["waves"], location["option"]
    print("The story's single cell (K10): today's method's curve (E1) and the hidden truth's trend in the **same** "
          "option × store cell, side by side in every week of phase 2. Source "
          f"`output/{story.SCENE_NAME}`; `python -m life_cycle_curve.story` writes it (the report reads no "
          "data).")
    # What the mandatory check does **and does not do** is printed (round 1 review I1): the record reads the
    # scene twice but derives it once, i.e. that check agrees by construction on the writing side and catches an
    # old / hand-edited record. What catches measurement drift is the `data` marked test; the report's reader must
    # know which tool defends what.
    print("The scene is the **first** candidate of `story.scene_candidates`. What pins this: the record **reads** "
          "the scene twice (the head of the candidate list and the same cell's chart row) but derives it **once** "
          "(the head of `sort_candidates`), so this section's check comparing those two copies catches an old or "
          "hand-edited record — not measurement drift. Measurement drift is caught by "
          "`test_scene_record_carries_the_first_candidate` in `tests/test_story.py`: it recomputes the record on "
          "disk live, compares it **dict by dict** (not a byte comparison) and matches it field by field with the first "
          "row of `scene_candidates`. That test is marked `data`: it runs only when the real v4 data "
          "(`LUMODA_V4_DB`) and `output/scene.json` are in place and is **skipped** in a clean copy — i.e. this "
          "guarantee works where the measurement is made, not on every run. That the record was written with "
          "today's code is enforced on every run by the `code` digest (if it does not hold the report does not "
          "print).")
    # The choice's reason (F4) is **measured** from two tables printed in ACCURACY: are the largest weight and the
    # largest bias really in this subcategory. Printing the claim without measuring it would be a sentence the
    # report does not compute (the flaw that bit this plan for five rounds). "Largest" is a maximum claim, not a
    # strict superiority: it holds on a tie too.
    breakdown = ARM(v, MAIN_PATH, k["season"], "E1")["sub"]
    weight = {name: x["weight"] for name, x in breakdown.items()}
    bias = {name: x["trend_bias"]["phase2"] for name, x in breakdown.items()}
    chosen = k["subcategory"]
    print(f"Subcategory {chosen} (F4): in ACCURACY {k['season']}'s subcategory with the largest λ0 weight "
          f"({pct_of(weight.get(chosen))}) and the largest E1 phase 2 bias "
          f"({ratio3(bias.get(chosen))}) — both numbers are printed there and tested here by a check. The pool "
          "numbers (the last two blocks) are **here**, not in DISCOVERY: DISCOVERY measures the published data and "
          "does not read the hidden truth, while the pool is the same material the scene is measured on (the "
          "truth's trend × the E1 curve); the answer to \"did you pick a freak cell\" stands next to the scene.")
    check(checks, "SCENE/source·path, season and subcategory",
          f"scene record path {s(MAIN_PATH)}, a test season and `story.SUBCATEGORY`",
          int(k["path"]) == MAIN_PATH and k["season"] in SEASONS
          and k["subcategory"] == story.SUBCATEGORY and k["curve_arm"] == "E1")
    check(checks, "SCENE/source·heaviest and most biased subcategory",
          f"{k['season']}: {chosen} largest in λ0 weight and in E1 phase 2 bias "
          f"({pct_of(weight.get(chosen))} · {ratio3(bias.get(chosen))})",
          chosen in weight
          and all(rnd(weight[chosen], 6) >= rnd(x, 6) for x in weight.values())
          and all(rnd(bias[chosen], 3) >= rnd(x, 3) for x in bias.values()))

    sub("scene: identity and summary")
    print(f"  option {scene['option_id']} «{scene['name']}» · store {scene['store_id']} "
          f"«{scene['store_name']}» · {k['season']} wave {s(int(scene['wave']))} · "
          f"path {s(int(k['path']))}")
    print(f"  window weeks {_closed(scene['window_range'])} (the "
          f"{s(metrics.WINDOW_WEEKS)} weeks before the decision), phase 2 weeks {_closed(scene['phase2_range'])} "
          "(the markdown period); the weeks are counted from the launch.")
    table(SCENE_MEASURE_HEADINGS, [
        ["E1 ratio (phase 2 ÷ window)", ratio3(scene["e1_ratio"])],
        ["actual ratio (phase 2 ÷ window)", ratio3(scene["actual_ratio"])],
        ["excess (E1 − actual)", ratio3(scene["excess"])],
        ["excess expected units", s(int(scene["excess_expected_units"]))],
        # The labels say they are **counts** (round 1 review I3): two rows above "window weeks 7–10" is printed,
        # so a bare "week 7" read like a real week number and the number check cannot catch it (7 ≤ 10, the check
        # counts whole numbers above 10)
        ["number of phase 2 weeks with E1 above the truth", s(int(scene["weeks_above"]))],
        ["number of measured phase 2 weeks", s(int(scene["phase2_weeks"]))],
        [f"window λ0 total (over {s(scene['window_days'])} in-stock days)",
         s(scene["window_lam0"], 1)],
        [f"phase 2 λ0 total (over {s(scene['phase2_days'])} in-stock days)",
         s(scene["phase2_lam0"], 1)]])
    # Round 1 review I2: the λ0 rows invite the reader to the division `(phase 2 λ0 ÷ days) ÷ (window λ0 ÷ days)`
    # (the unit sentence teaches λ0 ÷ days as the daily rate), but that division does **not give** the printed
    # `actual ratio`: the ratios are measured on λ0's trend component (`lam0_trend`), λ0 is the size of the demand
    # (day character included). The report does the division itself and prints the divergence.
    print("  " + _lam0_phrase(scene))
    check(checks, "SCENE/scene·head of the candidate list",
          f"the printed scene is the first row of the candidate list: {scene['option_id']} × {scene['store_id']}",
          bool(candidates) and all(scene[a] == candidates[0][a] for a in
                                   ("option_id", "name", "store_id", "store_name", "week", "e1_ratio",
                                    "actual_ratio", "excess_expected_units")))
    check(checks, "SCENE/scene·excess from printed ratios",
          f"scene ({scene['option_id']} × {scene['store_id']}): printed excess = printed E1 ratio − "
          f"printed actual ratio ({ratio3(scene['excess'])})",
          close(rnd(scene["excess"], 3), diff(scene["actual_ratio"], scene["e1_ratio"], 3)))
    excesses = [diff(a["actual_ratio"], a["e1_ratio"], 3) for a in candidates]

    sub("candidate list (the scene is the first row; per option the option's largest cell)")
    print("  The output of `story.scene_candidates`: excess from largest to smallest, on a tie the larger excess "
          "expected units first. The `excess` column is computed from the list's own two ratios (the record "
          "carries no excess per candidate) and **that the order follows this column** is tested by a check: "
          "the order can be rebuilt by hand.")
    # Round 1 review C1: the old sentence said "the measured excess is the same at option-wave level; the store only
    # changes the scale" and the same section's option block refuted it. Measured: `e1_ratio` comes from the curve
    # (option-wave level, the same in all the option's stores — a check), `actual_ratio` comes from the cell, so
    # `excess` changes with the store and the candidate row is the option's **largest** cell (`sort_candidates`
    # ... `groupby("option_id").head(1)`).
    e1_distinct = {ratio3(a["e1_ratio"]) for a in candidates}
    spread = diff(opt["min_excess"], opt["max_excess"], 3)
    candidate_gap = diff(excesses[1], excesses[0], 3) if len(excesses) > 1 else None
    # Re-review 2: that cell is **one** of the option's cells — the one with the largest excess.
    # "Not one of the option's cells" was plainly wrong.
    # The distinct printed values are listed sorted as text, as in the Turkish report: the English and the
    # Turkish number formats sort the same way (both separators sort before the digits)
    print("  There is a **single** cell per option and that cell is the one with the **largest excess** among the "
          "option's cells (not a randomly chosen cell): `sort_candidates` sorts by excess and keeps the first row "
          f"per option. The measured distinction is this: the `E1 ratio` is at option-wave level (the group's "
          f"curve), the same in all the option's stores — a check; in this list's {s(len(candidates))} "
          "candidates too "
          + ("a single value" if len(e1_distinct) == 1
             else f"{s(len(e1_distinct))} distinct values") + f" ({', '.join(sorted(e1_distinct))}). What "
          "changes is the `actual ratio`, i.e. `excess` changes with the store as well.")
    # C1's explanation is printed **in every scene** (re-review 1): the old code did not print the sentence at all
    # when the candidate gap rounded to 0.000, i.e. the fix itself could vanish silently.
    print(f"  The order's scale: the excess spread between stores in the scene's option is "
          f"{ratio3(spread)} (the option block below), the gap between candidates 1 and 2 of the list "
          + ("—" if _none(candidate_gap) else ratio3(candidate_gap))
          + f"; {_scale_phrase(spread, candidate_gap)}.")
    table(["rank", "option", "name", "store", "week of the largest excess", "E1 ratio", "actual ratio",
           "excess", "excess expected units"],
          [[s(i + 1), a["option_id"], a["name"], f"{a['store_id']} ({a['store_name']})",
            s(int(a["week"])), ratio3(a["e1_ratio"]), ratio3(a["actual_ratio"]), ratio3(f),
            s(int(a["excess_expected_units"]))]
           for i, (a, f) in enumerate(zip(candidates, excesses))])
    for i in range(len(excesses) - 1):
        check(checks, "SCENE/scene·candidates ordered by excess",
              f"candidate {s(i + 1)} → {s(i + 2)}: the printed excess does not increase",
              excesses[i] >= excesses[i + 1])

    sub("the scene's phase 2 weeks")
    days = [float(h["days"]) for h in weeks]
    e1 = [rnd(h["e1_ratio"], 3) for h in weeks]
    actual = [rnd(h["actual_ratio"], 3) for h in weeks]
    week_excess = [diff(h["actual_ratio"], h["e1_ratio"], 3) for h in weeks]
    units = [rnd(h["excess_expected_units"], SCENE_UNIT_DECIMALS) for h in weeks]
    day_total = sum(rnd(x, 0) for x in days)
    weighted = (sum(g * x for g, x in zip(days, actual)) / day_total) if day_total else None
    plain = sum(e1) / len(e1) if e1 else None
    unit_sum = rnd(sum(units), SCENE_UNIT_DECIMALS)
    # By `excess expected units`' own definition, from the **printed** cells: Σ excess × window daily λ0 × the
    # week's days. The window λ0 is printed to one decimal, the weekly excess to three; the window days are a whole
    # number (a check). Window: in every week the excess's half unit (0.0005 · rate · days) plus the rate's half
    # unit (0.05 ÷ window days) times the excess, plus the sum's print as a whole number (0.5).
    rate = rnd(scene["window_lam0"], 1) / rnd(scene["window_days"], 0)
    from_definition = rnd(sum(max(f, 0.0) * rate * g for f, g in zip(week_excess, days)), SCENE_UNIT_DECIMALS)
    definition_band = (sum(0.0005 * rate * g for g in days)
                       + sum(max(f, 0.0) * (0.05 / rnd(scene["window_days"], 0)) * g
                             for f, g in zip(week_excess, days)) + 0.5)
    print("  The weekly ratios are relative to the window too: `E1 ratio` is the curve's week ÷ the curve's window "
          "mean, `actual ratio` the week's daily trend ÷ the window's daily trend. `excess` is the gap of the two "
          "printed cells (exact equality, a check).")
    # The divergence is measured from the **unrounded** rebuild: the reader computes a mean from the printed
    # cells (0.1393) and compares it with the printed summary (0.139). Rounding both sides to three decimals and
    # subtracting hides the divergence it measures (printing "0.0000") and loosens the window by half a unit. The
    # window's derivation: the weekly values' print shifts at most 0.0005 (the weighted mean likewise), the
    # summary's own print another 0.0005.
    print(f"  The cell summary is built from these weeks: the `actual ratio` is the weeks' **day-weighted** "
          f"mean (with the printed cells {s(weighted, 4)}, the printed summary "
          f"{ratio3(scene['actual_ratio'])}; measured divergence "
          f"{s(abs(weighted - rnd(scene['actual_ratio'], 3)), 4)}, window "
          f"{s(RATIO_MEAN_BAND, 3)}), the `E1 ratio` is the weeks' **plain** mean "
          f"({s(plain, 4)} ↔ {ratio3(scene['e1_ratio'])}; measured divergence "
          f"{s(abs(plain - rnd(scene['e1_ratio'], 3)), 4)}, the same window) — every week of the phase 2 range "
          "was measured, so the plain mean is enough (a check).")
    # Round 1 review m7: the "day-weighted" vs "plain" distinction is stressed in bold, but if the in-stock days
    # are equal the two rules run **the same arithmetic**. Which one applies is measured and written.
    distinct_days = {rnd(x, 0) for x in days}
    print("  In this cell the weeks' in-stock days are "
          + (f"equal ({s(sorted(distinct_days)[0])} days): the two rules run the same arithmetic, the distinction "
             "stays in the definition and does not change the number in this row"
             if len(distinct_days) == 1
             else f"not equal ({s(len(distinct_days))} distinct values: "
                  f"{', '.join(s(x) for x in sorted(distinct_days))}): the day-weighted mean diverges from the "
                  "plain mean")
          + " — the `in-stock days` column shows it.")
    print(f"  `excess expected units` is built two ways: the sum of the weekly units "
          f"{s(unit_sum, SCENE_UNIT_DECIMALS)} (window "
          f"{s(band(len(units), SCENE_UNIT_DECIMALS) + 0.5, 3)}) and its definition — Σ excess × window "
          f"daily λ0 ({s(rate, 3)} = {s(scene['window_lam0'], 1)} ÷ {s(scene['window_days'])}) × "
          f"the week's days — {s(from_definition, SCENE_UNIT_DECIMALS)} (window {s(definition_band, 3)}); "
          f"the printed whole number {s(int(scene['excess_expected_units']))}. A negative week counts as zero: "
          "a week with E1 below does not melt the other weeks' excess.")
    # The `excess` column is printed **from the record** (not the report's own subtraction): the report prints the
    # record, the check tests the record. Printing the computed gap would make the column consistent by definition
    # and turn both the check and the test into a claim that passes by construction — if the measuring side
    # changes the report **must fall**, not silently print another internally consistent number.
    table(["week", "in-stock days", "E1 ratio", "actual ratio", "excess", "excess expected units"],
          [[s(int(h["week"])), s(h["days"]), ratio3(h["e1_ratio"]), ratio3(h["actual_ratio"]),
            ratio3(h["excess"]), s(a, SCENE_UNIT_DECIMALS)]
           for h, a in zip(weeks, units)])
    for h, f in zip(weeks, week_excess):
        check(checks, "SCENE/week·excess from printed ratios",
              f"week {s(int(h['week']))}: excess = printed E1 ratio − printed actual ratio",
              close(rnd(h["excess"], 3), f))
        check(checks, "SCENE/week·days whole",
              f"week {s(int(h['week']))}: in-stock days a whole number (the printed days are the raw days)",
              rnd(h["days"], 0) == float(h["days"]))
    check(checks, "SCENE/week·days whole", "window: in-stock days a whole number",
          rnd(scene["window_days"], 0) == float(scene["window_days"]))
    check(checks, "SCENE/week·phase 2 weeks complete",
          f"printed week count = measured phase 2 weeks = the range's length "
          f"({s(len(weeks))} weeks)",
          len(weeks) == int(scene["phase2_weeks"])
          == int(scene["phase2_range"][1]) - int(scene["phase2_range"][0]))
    check(checks, "SCENE/week·phase 2 days from the weeks",
          f"Σ printed in-stock days = printed phase 2 days ({s(day_total)})",
          close(day_total, rnd(scene["phase2_days"], 0)))
    check(checks, "SCENE/week·weeks above from printed weeks",
          f"weeks with E1 above = count of weeks with a positive printed excess "
          f"({s(int(scene['weeks_above']))})",
          sum(1 for f in week_excess if f > 0) == int(scene["weeks_above"]))
    check(checks, "SCENE/week·week of the largest excess",
          f"the scene's week is the week of the largest printed excess "
          f"({s(int(scene['week']))})",
          int(weeks[max(range(len(week_excess)), key=lambda i: week_excess[i])]["week"])
          == int(scene["week"]))
    check(checks, "SCENE/week·actual ratio day-weighted from the weeks",
          f"day-weighted mean {s(weighted, 4)} ↔ printed {ratio3(scene['actual_ratio'])} "
          f"({s(RATIO_MEAN_BAND, 3)} window)",
          weighted is not None
          and abs(weighted - rnd(scene["actual_ratio"], 3)) <= RATIO_MEAN_BAND)
    check(checks, "SCENE/week·E1 ratio the mean of the weeks",
          f"plain mean {s(plain, 4)} ↔ printed {ratio3(scene['e1_ratio'])} "
          f"({s(RATIO_MEAN_BAND, 3)} window)",
          plain is not None and abs(plain - rnd(scene["e1_ratio"], 3)) <= RATIO_MEAN_BAND)
    check(checks, "SCENE/week·excess expected units from the weeks",
          f"Σ weekly units {s(unit_sum, SCENE_UNIT_DECIMALS)} ↔ printed "
          f"{s(int(scene['excess_expected_units']))}",
          abs(unit_sum - int(scene["excess_expected_units"]))
          <= band(len(units), SCENE_UNIT_DECIMALS) + 0.5)
    check(checks, "SCENE/week·excess expected units from the definition",
          f"Σ excess × window daily λ0 × days = {s(from_definition, SCENE_UNIT_DECIMALS)} ↔ printed "
          f"{s(int(scene['excess_expected_units']))} ({s(definition_band, 3)} window)",
          abs(from_definition - int(scene["excess_expected_units"])) <= definition_band)

    sub(f"{k['subcategory']} pool: wave breakdown (path {s(int(k['path']))}, {k['season']})")
    # Which column of the `pool` row is the sum of the waves: only `cells`. `options` and `stores` are **distinct**
    # counts (the same store is open in many waves), so the sum of the wave rows does not give the pool — saying
    # "the sum of the waves in the count columns" would be wrong.
    print(f"  The pool is the **unfiltered** chart: a cell where E1 stays below the truth counts too (the scene "
          f"choice drops them, the measurement does not); in this measurement the cells without a positive excess "
          f"number {s(int(pool['excess_not_positive']))}. The `pool` row is the sum of the waves in the **cells** "
          "column (a check); `options` and `stores` are distinct counts, because the same store can be open in "
          "more than one wave: the store total of the wave rows is "
          f"{s(sum(int(d['stores']) for d in waves))}, the pool's distinct stores "
          f"{s(int(pool['stores']))}. "
          "In the spread columns the `pool` row is the pool's **own** value: the median is not the median of the "
          "wave medians. On an even number of cells the median is the mean of the two middle values, so it can "
          "carry half a unit.")
    table(["wave", "cells", "options", "stores", "min excess", "median excess", "max excess",
           "median excess expected units"],
          [_pool_row(s(int(d["wave"])), d) for d in waves]
          + [_pool_row("pool", pool)])
    for d in waves:
        _pool_checks(checks, f"wave {s(int(d['wave']))}", d)
    _pool_checks(checks, "pool", pool)
    _pool_checks(checks, f"option {location['option']['option_id']}", location["option"])
    check(checks, "SCENE/location·wave cells add up to the pool",
          f"Σ wave cells = the pool's cells ({s(int(pool['cells']))})",
          sum(int(d["cells"]) for d in waves) == int(pool["cells"]))

    sub("the scene's place in the pool")
    wave = [d for d in waves if int(d["wave"]) == int(scene["wave"])][0]
    print(f"  The scene's excess is {ratio3(scene['excess'])}: the pool's median "
          f"{ratio3(pool['median_excess'])} ({s(int(pool['cells']))} cells, "
          f"{s(int(pool['options']))} options, {s(int(pool['stores']))} stores), the median of the scene's wave "
          f"(wave {s(int(wave['wave']))}) {ratio3(wave['median_excess'])} and its range "
          f"{ratio3(wave['min_excess'])}–{ratio3(wave['max_excess'])}.")
    print(f"  The scene's option {opt['option_id']} is measured in {s(int(opt['stores']))} store cells: "
          f"excess {ratio3(opt['min_excess'])}–{ratio3(opt['max_excess'])} (median "
          f"{ratio3(opt['median_excess'])}), excess expected units "
          f"{s(opt['min_units'])}–{s(opt['max_units'])} "
          f"(median {s(opt['median_units'], SCENE_UNIT_DECIMALS)}). The width of the two printed ranges "
          f"across stores is measured: in excess {ratio3(spread)}, "
          f"in units {s(diff(opt['min_units'], opt['max_units'], 0))} units (from the printed ends). "
          f"In these {s(int(opt['stores']))} cells the `E1 ratio` is the same ({ratio3(opt['max_e1'])}, a check: "
          "the curve is read at option-wave level); what changes is the `actual ratio`. So the store changes both "
          "the scene's **excess** and its **scale**: the excess through the truth's trend in that store, the units "
          "through the store's demand size.")
    check(checks, "SCENE/location·the option's E1 ratio same across stores",
          f"option {opt['option_id']}: a single E1 ratio in {s(int(opt['cells']))} cells "
          f"({ratio3(opt['max_e1'])})",
          rnd(opt["min_e1"], 3) == rnd(opt["max_e1"], 3))
    print(f"  The scene's excess expected units are {s(int(scene['excess_expected_units']))}: the pool's median "
          f"{s(pool['median_units'], SCENE_UNIT_DECIMALS)}, wave {s(int(wave['wave']))}'s "
          f"median {s(wave['median_units'], SCENE_UNIT_DECIMALS)}, the pool's range "
          f"{s(pool['min_units'])}–{s(pool['max_units'])}.")
    # Round 1 review m2: the 630-value array is not printed in the report; what is printed is the **place**.
    print("  The percentiles come from the sorted array of the pool's `excess` values **at their printed place** "
          "(three decimals), by linear "
          "interpolation (`numpy.percentile`'s default definition): `pos = (cells − 1) × percentile "
          "÷ 100`, `value = lower neighbour + weight × (upper neighbour − lower neighbour)`. `rank` is the lower "
          "neighbour's place in the sorted array (smallest to largest, starting at 1), i.e. the row can be rebuilt "
          "by hand.")
    out = []
    for q in sorted(pool["percentile"], key=int):
        p, neighbours = pool["percentile"][q], pool["percentile_neighbours"][q]
        out.append([s(int(q)), ratio3(p), s(int(neighbours["rank"])), ratio3(neighbours["lower"]),
                    ratio3(neighbours["upper"]), ratio3(neighbours["weight"]),
                    s(int(pool["percentile_at_or_above"][q]))])
        # The window for rebuilding from the three printed cells (lower neighbour, upper neighbour, weight): each
        # one's half unit — the weight matters only if the neighbours differ — plus the percentile's own print
        window = 0.0005 * (2.0 + neighbours["weight"]) + 0.0005 * abs(rnd(neighbours["upper"], 3)
                                                                      - rnd(neighbours["lower"], 3))
        rebuilt = rnd(neighbours["lower"], 3) + rnd(neighbours["weight"], 3) * (rnd(neighbours["upper"], 3)
                                                                              - rnd(neighbours["lower"], 3))
        check(checks, "SCENE/location·percentile from neighbouring order statistics",
              f"percentile {s(int(q))} can be rebuilt from the printed neighbours ({s(window, 4)} window)",
              abs(rebuilt - rnd(p, 3)) <= window)
    table(["percentile", "value", "rank", "lower neighbour", "upper neighbour", "weight",
           "cells at or above"], out)
    # The neighbours' equality is **measured**, not claimed: if equal the weight does not change the result and the
    # percentile is a printed cell value itself; if they differ the interpolation is built with the weight
    equal = [q for q in pool["percentile_neighbours"]
             if rnd(pool["percentile_neighbours"][q]["lower"], 3)
             == rnd(pool["percentile_neighbours"][q]["upper"], 3)]
    print("  In this measurement the neighbours' printed values are "
          + ("equal at both percentiles" if len(equal) == len(pool["percentile_neighbours"])
             else f"equal at {s(len(equal))} percentiles, distinct at "
                  f"{s(len(pool['percentile_neighbours']) - len(equal))} percentiles")
          + ": where they are equal the weight does not change the result and the percentile is itself a "
            "**printed** cell value of the pool.")
    print(f"  The measured place: the scene's excess is within wave {s(int(wave['wave']))} "
          f"{_end_phrase(scene['excess'], wave)}, in the pool {_end_phrase(scene['excess'], pool)} and "
          f"{_percentile_phrase(scene['excess'], pool['percentile'])}; its excess expected units are within wave "
          f"{s(int(wave['wave']))} {_end_phrase(scene['excess_expected_units'], wave, 'units')}, "
          f"in the pool {_end_phrase(scene['excess_expected_units'], pool, 'units')}.")
    ordered_percentiles = [rnd(pool["percentile"][q], 3) for q in sorted(pool["percentile"], key=int)]
    check(checks, "SCENE/location·percentiles ordered",
          "median ≤ percentiles (smallest to largest) ≤ max",
          rnd(pool["median_excess"], 3) <= ordered_percentiles[0]
          and ordered_percentiles == sorted(ordered_percentiles)
          and ordered_percentiles[-1] <= rnd(pool["max_excess"], 3))
    at_or_above = [int(pool["percentile_at_or_above"][q]) for q in sorted(pool["percentile"], key=int)]
    check(checks, "SCENE/location·cell counts at or above percentiles",
          f"the cells above the upper percentile are not more than above the lower one, and within the pool "
          f"({at_or_above})",
          at_or_above == sorted(at_or_above, reverse=True) and 0 < at_or_above[-1]
          and at_or_above[0] <= int(pool["cells"]))
    for label, o in (("pool", pool), (f"wave {s(int(wave['wave']))}", wave),
                     (f"option {opt['option_id']}", opt)):
        check(checks, "SCENE/location·scene within the sets' ranges",
              f"{label}: the scene's excess and units are within the set's range",
              o["min_excess"] <= rnd(scene["excess"], 3) <= o["max_excess"]
              and o["min_units"] <= int(scene["excess_expected_units"]) <= o["max_units"])

    sub("what happens if the scene changes")
    print(f"  {s(len(SCENE_FRAGILE_KINDS))} checks of this section are tied to the scene's **present shape**; "
          "with their reason:")
    for reason, (kinds, explanation) in SCENE_FRAGILE.items():
        print(f"    {reason} → " + ", ".join(f"`{t.split('·')[-1]}`" for t in kinds)
              + f" ({explanation})")
    print(f"  When they fall this happens: `conservation()` raises and the **whole** `{REPORT_NAME}` is not printed, "
          "not only this section — the demo file, the articles' number check and the whole chain stop with it. "
          "A deliberate choice: the report does not print wrongly in silence, it does not print at all, and when the "
          "next scene is chosen a person decides.")


# ---------------------------------------------------------------------------
# DECOMPOSITION
# ---------------------------------------------------------------------------

PHASES = ("phase1", "phase2")
PHASE_LABELS = {"phase1": "phase 1 (full price)", "phase2": "phase 2 (markdown)"}
# The components the `non-life multiplier` leaves out (`metrics.decompose`'s definition: the product of the
# components other than life and static — the multiplier a pure life-cycle curve would miss)
NON_LIFE_EXCLUDED = ("static", "life")
# The rounding window between the product of the six printed cells and the printed actual ratio. Each cell is
# printed to three decimals (shifting at most half a unit), the product's own print adds another half unit: in
# the worst measured cell (`life` ≈ 0.19, actual ≈ 0.16) the total ≈ 1.3·10⁻³. The same logic as the `log share`
# block's printed-sum band; the equality itself is tested by a check on the RAW values.
PRINTED_PRODUCT_BAND = 0.002


def _printed_product(components: dict, names, excluded=()) -> float:
    """The product of the `names` components **as printed** (three decimals), printed to three decimals: so the
    row's product columns can be rebuilt by hand from the printed cells (the raw product could not be: round 5
    review, in three of four rows the product of the printed cells did not give the printed product)."""
    return rnd(math.prod(rnd(components[name], 3) for name in names if name not in excluded), 3)


def decomposition_section(v: ReportData, checks: list) -> None:
    print("This section says **what the truth's trend is made of**: how much of the late-season fall is the "
          "product's own life-cycle curve, how much the season, the store-day, cannibalisation. It does **not** "
          "say, and cannot say, which component an arm's error is in: the arms produce a single curve (it has "
          "to carry the life cycle, the season and the calendar together), there is no honest way to share the "
          "error out over the components (Task 6 finding). The make-up does not depend on the arm; the only "
          "number that depends on the arm is the bias.")
    components = list(referee.TREND_COMPONENTS)
    # The identity holds **on the raw values**: the product of the printed cells is built from six numbers rounded
    # to three decimals, so it diverges from the actual ratio by a window, and that window is written in the block
    # below. The preface cannot claim a band-free identity (round 6, R33): the reading order is preface → table.
    print(f"  Component order: {', '.join(components)} (`referee.TREND_COMPONENTS`); the product of the step "
          "ratios is the actual ratio itself **on the raw values**, there is no residual term. The product of the "
          "printed cells is given with its own window in the block below.")
    # The unit line is ACCURACY's counterpart: the pooled ratio is built over the same groups as
    # `metrics._pooled_ratio` with the same weight, but that is the **window** λ0, not ACCURACY's λ0 weight.
    print("  The unit of measurement is the (subcategory × wave) group; the pooled ratio is the mean of the groups "
          "weighted by their window λ0 (`metrics._pooled_ratio`: a group with no demand in the window has no ratio "
          "and does not enter the pool). The subcategory blocks build the same ratio over that subcategory's groups.")

    sub(f"the truth's make-up — path {s(MAIN_PATH)} (phase ÷ window ratios)")
    headers = ["season", "phase", "actual ratio"] + components + ["product", "non-life multiplier"]
    out = []
    # The reader's attempt to build the `non-life multiplier` from the printed cells **by division** leaves a
    # window wider than the product window (the denominator `life` is small). This block prints the largest
    # divergence **measured** in it: not an upper-bound claim, a number computed from the rows (round 6 finding 2).
    division_divergence = 0.0
    for season in v.seasons:
        det = DET(v, MAIN_PATH, season)
        check(checks, "DECOMPOSITION/source·decomposition arm", f"{season}: the decomposition computed from the E1 arm",
              det["decomposition_arm"] == "E1")
        for phase in PHASES:
            a = det["decomposition"][phase]
            if a["components"] is None:
                raise Missing(f"decomposition {season} {phase}: no components (no demand in the window)")
            # the set check BEFORE the product: a missing or renamed component must fall as a check, not as a
            # `KeyError` in the product
            check(checks, "DECOMPOSITION/make-up·component set",
                  f"{season} {phase}: the components are `referee.TREND_COMPONENTS` (in order)",
                  list(a["components"]) == components)
            if list(a["components"]) != components:
                continue
            product = math.prod(a["components"][name] for name in components)
            printed_product = _printed_product(a["components"], components)
            printed_non_life = _printed_product(a["components"], components, NON_LIFE_EXCLUDED)
            out.append([season, PHASE_LABELS[phase], ratio3(a["actual"])]
                       + [ratio3(a["components"][name]) for name in components]
                       + [ratio3(printed_product), ratio3(printed_non_life)])
            # The divergence of the `actual ÷ (life × static)` division built from the printed cells from the
            # printed column (the block note prints the largest of these)
            divisor = rnd(a["components"]["life"], 3) * rnd(a["components"]["static"], 3)
            if divisor:
                division_divergence = max(division_divergence,
                                          abs(rnd(rnd(a["actual"], 3) / divisor, 3) - printed_non_life))
            label = f"{season} {phase}"
            check(checks, "DECOMPOSITION/make-up·product gives the actual",
                  f"{label}: Π component ratio = actual ratio", close(product, a["actual"], rtol=1e-9))
            check(checks, "DECOMPOSITION/make-up·printed product equals the actual",
                  f"{label}: the product of the printed cells is at the printed actual ratio "
                  f"({s(PRINTED_PRODUCT_BAND, 3)} window)",
                  abs(printed_product - rnd(a["actual"], 3)) <= PRINTED_PRODUCT_BAND)
            check(checks, "DECOMPOSITION/make-up·phase ratios positive",
                  f"{label}: the actual and forecast ratios positive", a["actual"] > 0 and a["forecast"] > 0)
            check(checks, "DECOMPOSITION/make-up·non-life multiplier",
                  f"{label}: non-life = actual ÷ (life × static)",
                  close(a["non_life"],
                        a["actual"] / (a["components"]["life"] * a["components"]["static"]), rtol=1e-9))
            check(checks, "DECOMPOSITION/make-up·bias from printed values",
                  f"{label}: bias = forecast ÷ actual",
                  close(a["bias"], a["forecast"] / a["actual"], rtol=1e-9))
            check(checks, "DECOMPOSITION/make-up·actual equals the accuracy row",
                  f"{label}: the actual ratio equals the accuracy row's actual",
                  close(a["actual"], ROW(v, MAIN_PATH, season, "E1")[f"{phase}_actual"], rtol=1e-9))
            check(checks, "DECOMPOSITION/make-up·bias equals accuracy",
                  f"{label}: the bias equals accuracy's `trend_bias`",
                  close(a["bias"], ARM(v, MAIN_PATH, season, det["decomposition_arm"])
                        ["trend_bias"][phase], rtol=1e-9))
    print(f"  `product` is the product of the six printed cells (so the row can be rebuilt by hand): it can "
          f"diverge from the printed actual ratio by at most {s(PRINTED_PRODUCT_BAND, 3)}; the equality itself is "
          "tested by a check on the raw values. `non-life multiplier` = the product of the printed cells of the "
          f"components other than life and static ({', '.join(a for a in components if a not in NON_LIFE_EXCLUDED)}): "
          "the multiplier a pure life-cycle curve would miss. On the raw values it equals "
          "`actual ÷ (life × static)` (a check), but if you build that division from the **printed** cells it does "
          "not coincide exactly with this column: the largest divergence measured in this block is "
          f"{s(division_divergence, 3)} — the denominator (`life`) is small, so the division's rounding window is "
          "wider than the product window above.")
    table(headers, out)

    sub("log shares of the fall (summing to 1; a negative share is a component working against the fall)")
    print("  The printed total is the sum of six shares rounded to three decimals, so it can diverge from 1 by at "
          "most 0.002 (e.g. 1.001); the equality itself is tested by a check on the raw shares.")
    headers = ["season", "phase"] + components + ["total"]
    out = []
    for season in v.seasons:
        for phase in PHASES:
            a = DET(v, MAIN_PATH, season)["decomposition"][phase]
            if a["log_share"] is None:
                out.append([season, PHASE_LABELS[phase]] + ["—"] * (len(components) + 1))
                check(checks, "DECOMPOSITION/log share·no share without a fall",
                      f"{season} {phase}: the log share is undefined if the actual ratio is 1", a["actual"] == 1.0)
                continue
            shares = [a["log_share"][name] for name in components]
            total = rnd(sum(rnd(p, 3) for p in shares), 3)
            out.append([season, PHASE_LABELS[phase]] + [ratio3(p) for p in shares] + [ratio3(total)])
            label = f"{season} {phase}"
            check(checks, "DECOMPOSITION/log share·sums to 1", f"{label}: Σ log share = 1",
                  close(sum(shares), 1.0, rtol=1e-9))
            check(checks, "DECOMPOSITION/log share·printed sum 1", f"{label}: the printed shares sum to 1",
                  abs(total - 1.0) <= 0.002)
            for name in components:
                check(checks, "DECOMPOSITION/log share·definition",
                      f"{label} {name}: log share = log(ratio) ÷ log(actual)",
                      close(a["log_share"][name],
                            math.log(a["components"][name]) / math.log(a["actual"]), rtol=1e-9))
    table(headers, out)

    sub(f"bias per arm (forecast ÷ actual; path {s(MAIN_PATH)}) — the only number that depends on the arm")
    headers = ["season", "arm"] + [PHASE_LABELS[e] for e in PHASES]
    out = []
    for season in v.seasons:
        for arm in ARMS:
            k = ARM(v, MAIN_PATH, season, arm)
            out.append([season, arm] + [ratio3(k["trend_bias"][e]) for e in PHASES])
    table(headers, out)

    sub(f"the truth's make-up × subcategory — path {s(MAIN_PATH)}, phase 2")
    print("  `product` is again the product of the printed cells (the same rule and the same "
          f"{s(PRINTED_PRODUCT_BAND, 3)} window as the block above).")
    headers = ["season", "subcategory", "actual ratio"] + components + ["product"]
    out = []
    for season in v.seasons:
        det = DET(v, MAIN_PATH, season)["decomposition"]["sub"]
        # canonical (Turkish) label order: the Turkish report sorts the Turkish labels
        for name in ordering.sort_values(det, "subcategory"):
            a = det[name]["phase2"]
            if a["components"] is None:
                continue
            product = math.prod(a["components"][x] for x in components)
            printed_product = _printed_product(a["components"], components)
            out.append([season, name, ratio3(a["actual"])]
                       + [ratio3(a["components"][x]) for x in components] + [ratio3(printed_product)])
            check(checks, "DECOMPOSITION/make-up·subcategory product",
                  f"{season} {name} phase 2: Π component ratio = actual ratio",
                  close(product, a["actual"], rtol=1e-9))
            check(checks, "DECOMPOSITION/make-up·printed product equals the actual",
                  f"{season} {name} phase 2: the product of the printed cells is at the printed actual ratio "
                  f"({s(PRINTED_PRODUCT_BAND, 3)} window)",
                  abs(printed_product - rnd(a["actual"], 3)) <= PRINTED_PRODUCT_BAND)
    table(headers, out)


# ---------------------------------------------------------------------------
# MONEY
# ---------------------------------------------------------------------------

# The row descriptions are **neutral**: "cost" and "gain" presume a sign, and the measured headline came out
# negative (E3 makes less money than E1). `headline_reading` says what the sign means.
HEADLINE = ("e3_minus_e1", "E3 − E1", "the oracle curve's contribution gap to E1")
GAP_ROWS = (HEADLINE, ("e2a_minus_e1", "E2a − E1", "the stratified link's contribution gap to E1"),
            ("e2b_minus_e1", "E2b − E1", "regression cleaning's contribution gap to E1"))
# The headline's three readings; which one is printed depends on **the sign of the printed median**
HEADLINE_READINGS = {
    "+": ("knowing the truth's curve **gains** this much against E1: this is the cost of misreading the "
          "curve."),
    "-": ("knowing the truth's curve **loses** this much against E1. So in this decision chain reading the curve "
          "right does not raise the money, it lowers it: \"the cost of misreading the curve\" is negative in "
          "this data. Accuracy and money do not go the same way; in ACCURACY E3 is error-free by definition while "
          "in MONEY it stays below E1."),
    "0": ("the gap between knowing the truth's curve and E1 **cannot be told apart** at this scale "
          "(the median is zero at its printed place)."),
}


def headline_reading(median_: float, same: int, path_count: int) -> str:
    """The headline's reading: it derives from the sign of the **printed** median, not a fixed text. The direction
    count is written too, because the median's sign alone does not say how much the paths agree."""
    return (HEADLINE_READINGS[sign(median_)]
            + f" Paths: {s(same)}/{s(path_count)} in the same direction.")


def _metric_checks(v: ReportData, checks: list, label: str, o: dict) -> None:
    """The definitions of Markdown calendar's `summarise`: the internal consistency of the printed metrics."""
    check(checks, "MONEY/metric·total revenue", f"{label}: total revenue = season + outlet",
          close(o["total_revenue"], o["season_revenue"] + o["outlet_revenue"], rtol=1e-9))
    check(checks, "MONEY/metric·contribution definition", f"{label}: contribution = total revenue − supply cost",
          close(o["contribution"], o["total_revenue"] - o["supply_cost"], rtol=1e-9))
    check(checks, "MONEY/metric·left at exit", f"{label}: left at exit = stores + DC",
          close(o["exit_left_units"], o["exit_left_store_units"] + o["exit_left_dc_units"],
                rtol=1e-9))
    check(checks, "MONEY/metric·gross profit above contribution",
          f"{label}: gross profit ≥ contribution (sold cost ≤ supply cost)", o["gross_profit"] >= o["contribution"])
    check(checks, "MONEY/metric·positive supply", f"{label}: supply units and cost value positive",
          o["supply_units"] > 0 and o["supply_cost"] > 0)
    check(checks, "MONEY/metric·markdown below revenue", f"{label}: markdown TRY below total revenue",
          0 <= o["markdown_try"] <= o["total_revenue"])
    check(checks, "MONEY/metric·marked-down option count", f"{label}: marked-down options ≤ option count",
          0 <= o["marked_down_options"] <= o["option_count"])


def money_section(v: ReportData, checks: list) -> None:
    print(f"Money grid: {s(len(constants.PATHS))} paths × (Lumoda + {s(len(SEASONS))} seasons × "
          f"({s(len(MONEY_ARMS))} curve arms + the `rule` control)) = {s(len(grid_names()))} FULL runs. "
          "The arm consuming the curve is Markdown calendar's `opt` arm; the measure is the season contribution "
          "(contribution = total revenue − supply cost value).")
    print(f"  {NARRATIVE_ASSUMPTIONS['same_goods']}.")
    names = grid_names()
    runs = v.game["runs"]
    check(checks, "MONEY/grid·no curve overlap",
          "no two arms carry the same curve within the same (path, season)", not v.game.get("curve_overlap"))
    codes = {runs[name]["measure_code"] for name in names}
    check(checks, "MONEY/grid·one measure code", "every run measured with the same measure code", len(codes) == 1)
    for name in names:
        r = runs[name]
        check(checks, "MONEY/run·valid", f"{name}: the run is valid", r.get("valid") is True)
        check(checks, "MONEY/run·option table recorded",
              f"{name}: the option table file the measurement read is in the record", bool(r.get("option_table")))
        check(checks, "MONEY/run·measured against its path's Lumoda run",
              f"{name}: `lumoda_key` is the key of its path's Lumoda run",
              r.get("lumoda_key") == (runs.get(game.run_name(r["path"], LUMODA)) or {}).get("key"))
        if r["arm"] == LUMODA:
            # Lumoda carries metrics **keyed by season** (path 0's the calibration seasons' too) and no
            # contracts: it is the base run, `run_one` writes no `conservation` for it. The internal consistency of
            # the metrics is therefore checked **per season**.
            blocks = r["metrics"]
            check(checks, "MONEY/Lumoda·season blocks",
                  f"{name}: both measured test seasons are in the record ({', '.join(sorted(blocks))})",
                  set(v.seasons) <= set(blocks))
            check(checks, "MONEY/Lumoda·option table per season",
                  f"{name}: an option table recorded for every metrics block",
                  set(r["option_table"] or {}) == set(blocks))
            for season in sorted(blocks):
                _metric_checks(v, checks, f"{name} {season}", blocks[season])
            if not set(v.seasons) <= set(blocks):
                continue              # the `Lumoda·season blocks` check already dropped this
            check(checks, "MONEY/Lumoda·season contributions sum",
                  f"{name}: the test seasons' contribution sum is the `totals` contribution "
                  "(the calibration seasons do not enter the total)",
                  close(sum(float(blocks[z]["contribution"]) for z in v.seasons),
                        TOT(v, r["path"], LUMODA)["metrics"]["contribution"], rtol=1e-9))
        else:
            check(checks, "MONEY/run·contracts", f"{name}: {', '.join(CONSERVATION_FIELDS)}",
                  all((r.get("conservation") or {}).get(x) is True for x in CONSERVATION_FIELDS))
            _metric_checks(v, checks, name, r["metrics"])
    for path in v.paths:
        for season in v.seasons:
            base = OPT(v, path, season, MONEY_ARMS[0])["metrics"]
            identities = {OPT(v, path, season, MONEY_ARMS[0]).get("curve_identity")}
            # The base arm is NOT in the "same across arms" loop (a comparison with itself cannot fall); it still
            # enters the curve identity set, because the claim there is the set's **distinctness**
            for arm in [a for a in MONEY_ARMS if a != MONEY_ARMS[0]]:
                r = OPT(v, path, season, arm)
                label = f"path {path} {season} {arm}"
                check(checks, "MONEY/same goods·supply cost same across arms",
                      f"{label}: supply cost value byte-equal to {MONEY_ARMS[0]}'s",
                      r["metrics"]["supply_cost"] == base["supply_cost"])
                check(checks, "MONEY/same goods·supply units same across arms",
                      f"{label}: supply units equal to {MONEY_ARMS[0]}'s",
                      r["metrics"]["supply_units"] == base["supply_units"])
                check(checks, "MONEY/same goods·option count same across arms",
                      f"{label}: option count equal to {MONEY_ARMS[0]}'s",
                      r["metrics"]["option_count"] == base["option_count"])
                check(checks, "MONEY/run·curve label", f"{label}: the run record's `curve` field is the arm label",
                      r.get("curve") == arm)
                check(checks, "MONEY/run·curve identity present", f"{label}: the injected curve's content identity",
                      bool(r.get("curve_identity")))
                identities.add(r.get("curve_identity"))
            check(checks, "MONEY/run·curve identities distinct",
                  f"path {path} {season}: the four arms' curve identities differ from each other",
                  len(identities) == len(MONEY_ARMS))

    for season in (*v.seasons, TOTAL):
        sub(f"`opt` contribution (TRY m) — {SEASON_LABELS[season]}")
        headers = ["arm"] + [f"path {s(int(p))}" for p in v.paths] + ["path median"]
        out = []
        for arm in (LUMODA, constants.CONTROL, *MONEY_ARMS):
            if arm == LUMODA and season != TOTAL:
                continue                       # the Lumoda run is not split by season: total only
            values = [contribution_mtry(v, p, season, arm) for p in v.paths]
            out.append([arm] + [s(x, 2) for x in values] + [s(median(values, 2), 2)])
        table(headers, out)

    sub("the Lumoda base's season contributions (TRY m; the base run carries metrics split by season)")
    lumoda_seasons = sorted({z for path in v.paths
                             for z in RUN(v, game.run_name(int(path), LUMODA))["metrics"]})
    headers = ["path"] + [SEASON_LABELS.get(z, z) for z in lumoda_seasons] + ["test seasons total",
                                                                              "`totals` contribution"]
    out = []
    for path in v.paths:
        blocks = RUN(v, game.run_name(int(path), LUMODA))["metrics"]
        cells = [s(mtry(blocks[z]["contribution"]), 2) if z in blocks else "—" for z in lumoda_seasons]
        # A missing season block falls in the `Lumoda·season blocks` check; the table prints it "—"
        test_total = rnd(sum(rnd(mtry(blocks[z]["contribution"]), 2) for z in v.seasons
                             if z in blocks), 2)
        out.append([s(int(path))] + cells + [s(test_total, 2),
                                             s(contribution_mtry(v, path, TOTAL, LUMODA), 2)])
    table(headers, out)
    print("  The calibration seasons (only in path 0's Lumoda run) do **not** enter `totals`: "
          "the total is only the two measured test seasons. The last two columns can diverge by one print step "
          f"({s(band(len(v.seasons)), 3)} TRY m) — the left is the sum of the two printed values, the right the "
          "print of the raw total; the check runs on the raw values.")

    sub("the two seasons' total from the printed season contributions")
    print(f"  The last two columns can diverge by {s(band(len(v.seasons)), 3)} TRY m: the left is the print of the "
          "raw total in the record, the right the sum of the two printed season contributions. The equality is "
          "tested by a check within this window.")
    headers = ["arm", "path"] + [SEASON_LABELS[z] for z in v.seasons] + ["total", "sum of the printed"]
    out = []
    for arm in (constants.CONTROL, *MONEY_ARMS):
        for path in v.paths:
            per_season = [contribution_mtry(v, path, z, arm) for z in v.seasons]
            tot = contribution_mtry(v, path, TOTAL, arm)
            by_hand = rnd(sum(rnd(x, 2) for x in per_season), 2)
            out.append([arm, s(int(path))] + [s(x, 2) for x in per_season] + [s(tot, 2), s(by_hand, 2)])
            check(checks, "MONEY/total·sum of the seasons",
                  f"path {path} {arm}: the two seasons' total is the sum of the printed season contributions "
                  f"(band {s(band(len(per_season)), 3)} TRY m)",
                  abs(rnd(tot, 2) - by_hand) <= band(len(per_season)))
    table(headers, out)

    for season in (*v.seasons, TOTAL):
        b = (v.game.get("cost") or {}).get(season)
        if not b or "note" in b:
            raise Missing(f"cost {season}: {b.get('note') if b else 'none'}")
        check(checks, "MONEY/cost·key set",
              f"{SEASON_LABELS[season]}: the cost record carries three gaps and the side effects",
              set(b) == {a for a, _, _ in GAP_ROWS} | {"side_effects"})
        if set(b) != {a for a, _, _ in GAP_ROWS} | {"side_effects"}:
            continue
        sub(f"gap to E1 (TRY m) — {SEASON_LABELS[season]}; every path from two printed contributions")
        headers = ["gap", "what"] + [f"path {s(int(p))}" for p in v.paths] + ["path median", "same direction"]
        out = []
        for key, label, what in GAP_ROWS:
            arm = label.split(" − ")[0]
            gaps = [diff(contribution_mtry(v, p, season, "E1"), contribution_mtry(v, p, season, arm), 2)
                    for p in v.paths]
            med = median(gaps, 2)
            way = sign(med)
            same = sum(1 for x in gaps if sign(x) == way)
            out.append([label, what] + [signed(x, 2) for x in gaps] + [signed(med, 2),
                                                                       f"{s(same)}/{s(len(gaps))}"])
            record = b[key]
            check(checks, "MONEY/cost·path gap from printed contributions",
                  f"{SEASON_LABELS[season]} {label}: every path's gap from two printed contributions "
                  f"(within the {s(band(2), 3)} TRY m rounding window of the record's gap)",
                  all(abs(rnd(mtry(record["path_gaps"][str(int(p))]), 2) - x) <= band(2)
                      for p, x in zip(v.paths, gaps)))
            check(checks, "MONEY/cost·path gap exactly the record",
                  f"{SEASON_LABELS[season]} {label}: the record's path gap is exactly the RAW contribution gap "
                  "(closes the gap the printed window leaves)",
                  all(close(record["path_gaps"][str(int(p))],
                            raw_contribution(v, p, season, arm) - raw_contribution(v, p, season, "E1"), rtol=1e-9)
                      for p in v.paths))
            check(checks, "MONEY/cost·median from printed gaps",
                  f"{SEASON_LABELS[season]} {label}: the path median is the median of the printed gaps "
                  f"(within the {s(band(2), 3)} TRY m window of the record's median)",
                  abs(rnd(mtry(record["median"]), 2) - med) <= band(2))
            check(checks, "MONEY/cost·direction from printed gaps",
                  f"{SEASON_LABELS[season]} {label}: the record's direction is the sign of the printed median",
                  record["direction"] == way)
            check(checks, "MONEY/cost·same-direction count",
                  f"{SEASON_LABELS[season]} {label}: the record's direction count from the printed gaps",
                  int(record["direction_count"]) == same)
            check(checks, "MONEY/cost·path count", f"{SEASON_LABELS[season]} {label}: five paths",
                  int(record["path_count"]) == len(constants.PATHS))
        table(headers, out)

    headline_gaps = [diff(contribution_mtry(v, p, TOTAL, "E1"), contribution_mtry(v, p, TOTAL, "E3"), 2)
                     for p in v.paths]
    med_headline = median(headline_gaps, 2)
    headline_same = sum(1 for x in headline_gaps if sign(x) == sign(med_headline))
    print(f"\nHEADLINE · {HEADLINE[1]} ({HEADLINE[2]}, {SEASON_LABELS[TOTAL]}, path median): "
          f"{signed(med_headline, 2)} TRY m — "
          f"{headline_reading(med_headline, headline_same, len(headline_gaps))}")
    print("  The headline is from the test options' contribution only; the revenue flowing to non-test options is "
          "in the SIDE EFFECTS row below and does **not** enter the headline (K6).")

    sub("SIDE EFFECTS · the arms' non-test revenue gap (TRY m; two-season total) — a separate row, "
        "not in the headline")
    print("  Each arm's non-test option revenue gap to Lumoda. The gap table below is built from these rows, so the "
          "SIDE EFFECTS gaps can also be recomputed from two printed values. Note: the `path median` column of the "
          "table below is **the median of the gaps, not the gap of the medians** — the median is not linear, so the "
          "two numbers diverge and can even have opposite signs. The median gap there cannot be built by "
          "subtracting this table's two medians; it is built from the gap row's own path cells.")
    headers = ["arm"] + [f"path {s(int(p))}" for p in v.paths] + ["path median"]
    out = []
    for arm in (constants.CONTROL, *MONEY_ARMS):
        values = [side_mtry(v, p, TOTAL, arm) for p in v.paths]
        out.append([arm] + [s(x, 2) for x in values] + [s(median(values, 2), 2)])
    table(headers, out)

    sub("SIDE EFFECTS · gap to E1 (TRY m) — not in the headline")
    headers = ["gap"] + [f"path {s(int(p))}" for p in v.paths] + ["path median", "same direction"]
    out = []
    for key, label, _ in GAP_ROWS:
        arm = label.split(" − ")[0]
        gaps = [diff(side_mtry(v, p, TOTAL, "E1"), side_mtry(v, p, TOTAL, arm), 2) for p in v.paths]
        med = median(gaps, 2)
        way = sign(med)
        same = sum(1 for x in gaps if sign(x) == way)
        out.append([label] + [signed(x, 2) for x in gaps] + [signed(med, 2),
                                                             f"{s(same)}/{s(len(gaps))}"])
        record = (v.game["cost"][TOTAL]["side_effects"] or {})[key]
        check(checks, "MONEY/side effects·path gap from printed values",
              f"{label} side effects: every path's gap from two printed values "
              f"({s(band(2), 3)} TRY m window)",
              all(abs(rnd(mtry(record["path_gaps"][str(int(p))]), 2) - x) <= band(2)
                  for p, x in zip(v.paths, gaps)))
        check(checks, "MONEY/side effects·path gap exactly the record",
              f"{label} side effects: the record's path gap is exactly the RAW side-effect gap",
              all(close(record["path_gaps"][str(int(p))],
                        raw_side(v, p, TOTAL, arm) - raw_side(v, p, TOTAL, "E1"), rtol=1e-9)
                  for p in v.paths))
        check(checks, "MONEY/side effects·median from printed gaps",
              f"{label} side effects: the median from the printed gaps ({s(band(2), 3)} TRY m window)",
              abs(rnd(mtry(record["median"]), 2) - med) <= band(2))
    table(headers, out)
    for season in (*v.seasons, TOTAL):
        check(checks, "MONEY/side effects·separate key",
              f"{SEASON_LABELS[season]}: the side effects a separate key in the cost record",
              isinstance(v.game["cost"][season].get("side_effects"), dict))
        if not isinstance(v.game["cost"][season].get("side_effects"), dict):
            continue
        for key, label, _ in GAP_ROWS:
            b_, side_ = v.game["cost"][season], v.game["cost"][season]["side_effects"]
            if key not in b_ or key not in side_:
                continue                      # the `cost·key set` check already dropped this
            headline_med, side_med = b_[key]["median"], side_[key]["median"]
            if headline_med == 0.0 and side_med == 0.0:
                # The claim is an **inequality**: if both are exactly zero it cannot hold. The rule is not to loosen
                # the threshold but to drop THIS CELL's check; that it was dropped is printed too.
                print(f"  [{SEASON_LABELS[season]} {label}: the headline and side-effect medians are **both exactly "
                      "zero**; the \"side effects apart from the headline\" check cannot hold in this cell and "
                      "was dropped — the threshold was not loosened]")
                continue
            check(checks, "MONEY/side effects·apart from the headline",
                  f"{SEASON_LABELS[season]} {label}: the side-effect median is not equal to the headline median "
                  "(if it were the same number one would be reading the other)",
                  not close(headline_med, side_med, rtol=1e-12))

    sub("against the Lumoda base (TRY m; two-season total)")
    headers = ["arm", "path", "contribution", "Lumoda", "gap"]
    out = []
    for arm in (constants.CONTROL, *MONEY_ARMS):
        for path in v.paths:
            o, lum = contribution_mtry(v, path, TOTAL, arm), contribution_mtry(v, path, TOTAL, LUMODA)
            out.append([arm, s(int(path)), s(o, 2), s(lum, 2), signed(diff(lum, o, 2), 2)])
    table(headers, out)

    sub("other metrics (two-season total; additive metrics)")
    headers = ["arm", "path", "total revenue", "gross profit", "markdown TRY", "left at exit", "dead stock",
               "supply cost value"]
    out = []
    for arm in (LUMODA, constants.CONTROL, *MONEY_ARMS):
        for path in v.paths:
            o = TOT(v, path, arm)["metrics"]
            out.append([arm, s(int(path)), s(mtry(o["total_revenue"]), 2), s(mtry(o["gross_profit"]), 2),
                        s(mtry(o["markdown_try"]), 2), s(o["exit_left_units"]),
                        s(o["dead_stock_units"]), s(mtry(o["supply_cost"]), 2)])
            _metric_checks(v, checks, f"total path {path} {arm}", o)
            check(checks, "MONEY/total·valid", f"total path {path} {arm}: present and valid",
                  TOT(v, path, arm).get("valid") is True)
            check(checks, "MONEY/total·run list",
                  f"total path {path} {arm}: which runs it was summed from is in the record",
                  bool(TOT(v, path, arm).get("runs")))
    table(headers, out)
    for path in v.paths:
        check(checks, "MONEY/total·arm set", f"path {path}: the totals are the four arms + rule + Lumoda",
              set(v.game["totals"][str(int(path))]) == {*MONEY_ARMS, constants.CONTROL, LUMODA})

    sub("contribution gap = revenue gap (the same goods: the supply exactly equal across arms)")
    print(f"  The two columns are exactly equal on the **raw** values (the supply is byte-equal across arms); their "
          f"printed forms can diverge by {s(diff_band(2), 3)} TRY m, because each gap rounds its two operands to their "
          "printed place and subtracts. The equality itself is tested by a check on the raw values.")
    headers = ["arm", "path", "contribution gap", "revenue gap"]
    out = []
    for arm in ("E2a", "E2b", "E3"):
        for path in v.paths:
            kf = diff(contribution_mtry(v, path, TOTAL, "E1"), contribution_mtry(v, path, TOTAL, arm), 2)
            cf = diff(mtry(TOT(v, path, "E1")["metrics"]["total_revenue"]),
                      mtry(TOT(v, path, arm)["metrics"]["total_revenue"]), 2)
            out.append([f"{arm} − E1", s(int(path)), signed(kf, 2), signed(cf, 2)])
            check(checks, "MONEY/same goods·contribution gap exactly the revenue gap",
                  f"path {path} {arm} − E1: RAW contribution gap = RAW revenue gap (supply byte-equal; closes the "
                  "gap the printed window leaves)",
                  close(raw_contribution(v, path, TOTAL, arm) - raw_contribution(v, path, TOTAL, "E1"),
                        float(TOT(v, path, arm)["metrics"]["total_revenue"])
                        - float(TOT(v, path, "E1")["metrics"]["total_revenue"]), rtol=1e-9))
            check(checks, "MONEY/same goods·contribution gap equals the revenue gap",
                  f"path {path} {arm} − E1: contribution gap = revenue gap (as the supply is byte-equal; "
                  f"as two gaps are compared the window is {s(diff_band(2), 3)} TRY m)",
                  abs(kf - cf) <= diff_band(2))
    table(headers, out)


# ---------------------------------------------------------------------------
# CONTROL
# ---------------------------------------------------------------------------


def _cal(v: ReportData) -> dict:
    if v.calibration is None:
        raise Missing("calibration.json (python -m life_cycle_curve.game money)")
    return v.calibration


def chosen_value(block: dict, name: str) -> float:
    """The value the calibration chose (`rule` → α, `uniform` → rate)."""
    return block["alpha"] if name == "rule" else block["rate"]


def control_section(v: ReportData, checks: list) -> None:
    cal = _cal(v)
    print("The `rule` control arm (K5/F5): it **never consumes** the curve, so its run key does not change when "
          "the curve changes and it is a single run per (path, season). The curve arms' gaps are read against E1, "
          "not against this base; `rule` shows the grid's own noise.")
    alpha = cal["rule"]["alpha"]
    print(f"  The calibration's α: {ratio3(alpha)}; uniform rate: {pct_of(cal['uniform']['rate'])} "
          f"(criterion: {cal['criterion']}).")

    sub("`rule` runs")
    headers = ["path", "season", "α", "contribution (TRY m)", "curve field", "run name"]
    out = []
    count = 0
    for path in v.paths:
        for season in v.seasons:
            r = RULE(v, path, season)
            count += 1
            out.append([s(int(path)), season, ratio3(r["parameters"].get("alpha")),
                        s(mtry(r["metrics"]["contribution"]), 2), "none" if "curve" not in r else r["curve"],
                        r["name"]])
            label = f"path {path} {season}"
            check(checks, "CONTROL/rule·sees no curve", f"{label}: the `rule` record carries no curve",
                  "curve" not in r and "curve_identity" not in r)
            check(checks, "CONTROL/rule·α from the calibration", f"{label}: the run's α is the calibration's α",
                  close(r["parameters"].get("alpha"), alpha))
            check(checks, "CONTROL/rule·arm label", f"{label}: the run's arm is `rule`",
                  r["arm"] == constants.CONTROL)
            check(checks, "CONTROL/rule·measure code", f"{label}: the same measure code as the `opt` runs",
                  r["measure_code"] == OPT(v, path, season, "E1")["measure_code"])
    table(headers, out)
    check(checks, "CONTROL/calibration·measure code", "the calibration measured with the grid's measure code",
          cal.get("measure_code") == OPT(v, MAIN_PATH, v.seasons[0], "E1")["measure_code"])
    check(checks, "CONTROL/calibration·scale", "the calibration at the report's scale", cal.get("scale") == v.scale)

    sub("`rule` and the curve arms (two-season total, TRY m)")
    headers = ["path", "rule", "E1", "E1 − rule", "E3", "E3 − rule"]
    out = []
    for path in v.paths:
        kr, e1, e3 = (contribution_mtry(v, path, TOTAL, k) for k in (constants.CONTROL, "E1", "E3"))
        out.append([s(int(path)), s(kr, 2), s(e1, 2), signed(diff(kr, e1, 2), 2), s(e3, 2),
                    signed(diff(kr, e3, 2), 2)])
    table(headers, out)

    for name, label, column, fmt in (("rule", "α (the `rule` arm's markdown depth coefficient)",
                                      "α", ratio3),
                                     ("uniform", "uniform rate", "rate", lambda x: pct_of(x))):
        block = cal[name]
        tab = [x for x in block["table"] if x.get("valid") is not False]
        if not tab:
            raise Missing(f"calibration {name}: no valid grid row")
        sub(f"calibration grid — {label}")
        # The best is chosen by the **printed** total and ties are not separated (round 4): `max` silently takes the
        # first row, then the `chosen the best row` check compares that choice with the raw α in the record — a
        # sentence that cannot be checked or a false alarm.
        best_total = max(rnd(mtry(x["total"]), 2) for x in tab)
        bests = [x for x in tab if rnd(mtry(x["total"]), 2) == best_total]
        best = bests[0]
        out = []
        for x in sorted(tab, key=lambda z: z["value"]):
            d = diff(mtry(best["total"]), mtry(x["total"]), 2)
            share = ratio(d, mtry(best["total"]), 2, 2)
            out.append([fmt(x["value"]), s(mtry(x["total"]), 2), signed(d, 2),
                        pct_of(share) if share is not None else "—",
                        "chosen" if close(x["value"], chosen_value(block, name)) else
                        ("best (tied)" if x in bests else "")])
        table([column, "total of the two calibration seasons (TRY m)", "gap to the best", "share", ""], out)
        chosen = chosen_value(block, name)
        if len(bests) > 1:
            print("  The highest total is **equal** at the printed place ("
                  + " = ".join(fmt(x["value"]) for x in bests)
                  + f"): the printed numbers do not separate these values, the chosen {fmt(chosen)} comes from "
                    "among them and the report does not break the tie.")
        check(checks, "CONTROL/calibration·chosen the best row",
              f"{name}: the chosen value is the row giving the highest printed total (one of them if tied)",
              any(close(x["value"], chosen) for x in bests))
        check(checks, "CONTROL/calibration·grid row count",
              f"{name}: the grid has at least three values (so an inner point can be chosen)", len(tab) >= 3)
        check(checks, "CONTROL/calibration·grid values unique",
              f"{name}: no value twice in the grid",
              len({x["value"] for x in tab}) == len(tab))
        # The published claim: computed from the **printed** grid instead of trusting the record's boolean
        values = sorted(x["value"] for x in tab)
        at_edge = not (values[0] < chosen < values[-1])
        check(checks, "CONTROL/calibration·not at the grid edge",
              f"{name}: the chosen {fmt(chosen)} is not at the edge of the printed grid "
              f"(smallest {fmt(values[0])}, largest {fmt(values[-1])})", not at_edge)
        check(checks, "CONTROL/calibration·grid edge agrees with the record",
              f"{name}: the record's `at_grid_edge` equals the one computed from the printed grid",
              bool(block.get("at_grid_edge")) == at_edge)
        rest = [x for x in tab if x not in bests]
        second = (max(rest, key=lambda x: rnd(mtry(x["total"]), 2)) if rest else bests[-1])
        span = diff(mtry(second["total"]), mtry(best["total"]), 2)
        share = ratio(span, mtry(best["total"]), 2, 2)
        print(f"  The table is **flat**: the gap between the best ({fmt(best['value'])}) and the second "
              f"({fmt(second['value'])}) is {s(span, 2)} TRY m, i.e. {pct_of(share)}. "
              "The calibration **chose** a value; it did not show that the value is right.")


# ---------------------------------------------------------------------------
# LIMITS
# ---------------------------------------------------------------------------


def _best_arms(v: ReportData, season: str) -> list[str]:
    """A season's best arms per measure (the **same** computation as the table ACCURACY prints: the measure list
    is `BEST_CRITERIA`, a single source). Arms equal at the printed place merge into one string like `"E2a = E2b"`,
    i.e. that measure does not count as agreement."""
    return [" = ".join(_best(v, MAIN_PATH, season, [k for k in ARMS if k != "E3"], field_,
                             distance)[0])
            for field_, _label, distance in BEST_CRITERIA]


def limits_section(v: ReportData, checks: list) -> None:
    season = v.seasons[0]
    e0 = ROW(v, MAIN_PATH, season, "E0")
    e1 = ROW(v, MAIN_PATH, season, "E1")
    tail = ARM(v, MAIN_PATH, season, "E1")["tail"]
    print("1. **The curve's shape is a gift in this data set** (F2): the hidden truth's trend can be read and the "
          "oracle arm (E3) can be built. In real life nobody has it; so E3 is not a target, it is an upper "
          "bound.")
    print("2. **WAPE is asymmetric**: over-forecasting is penalised without bound, under-forecasting at most 1. "
          f"In {season} path {s(MAIN_PATH)} E0 under-forecasts (phase 1 bias "
          f"{ratio3(e0['bias_phase1'])}), E1 over-forecasts ({ratio3(e1['bias_phase1'])}); so every "
          "E0 comparison is read **together** with the symmetric column "
          f"(E0 {ratio3(e0['wape'])} | {ratio3(e0['symmetric_wape'])}, "
          f"E1 {ratio3(e1['wape'])} | {ratio3(e1['symmetric_wape'])}).")
    # The claim is agreement **per cell**: looking at the union of the seasons would print "the measures do not put
    # them in the same order" on a measurement where every cell agrees but the seasons choose different arms — while
    # ACCURACY says the opposite in those cells (round 2 finding 1).
    cells = {z: _best_arms(v, z) for z in v.seasons}
    # Three separate cases: do the four measures give **one** choice; is that choice a **tie**; in which cells the
    # measures really choose **different** arms
    single_choice = {z: len(set(x)) == 1 for z, x in cells.items()}
    tied = {z: single_choice[z] and " = " in x[0] for z, x in cells.items()}
    all_single = all(single_choice.values())
    all_agree = all_single and not any(tied.values())
    # The choice strings can be `"E2a = E2b"` on a tie: the arm list must be built **from the arms**, otherwise an
    # unreadable list like "the arms coming out best: E2a, E2a = E2b, E2b" is printed
    arms = sorted({k for x in cells.values() for choice in x for k in choice.split(" = ")})
    if all_agree and len(arms) == 1:
        print(f"3. **In every measured cell the best of all four measures is the same arm ({arms[0]})**: in this "
              "data the measures put them in the same order. The report still builds no superiority row on a "
              "single measure — the measures differ in character (one asymmetric, one symmetric, one late phase, "
              "one tail) and the order may diverge in other data; the columns in ACCURACY are read "
              "together.")
    elif all_agree:
        choice = " · ".join(f"{SEASON_LABELS[z]} → {x[0]}" for z, x in cells.items())
        print(f"3. **In every cell the four measures choose the same arm, but the cells choose different arms** "
              f"({choice}): the measures do not diverge within a cell, they diverge between cells. The report "
              "still builds no superiority row on a single measure; the columns in ACCURACY are read together.")
    elif all_single:
        # The agreement was broken by a tie: the measures DO put them in the same order, they only do not separate
        # two arms. The old code printed "not in the same order" here with an empty season list.
        choice = " · ".join(f"{SEASON_LABELS[z]} → {x[0]}" for z, x in cells.items())
        print("3. **The measures put them in the same order but do not separate two arms** "
              f"({choice}): the best of the four measures is the same in every cell, but that choice is two arms "
              "**equal** at the printed place. This is not an order, it is a failure to tell apart: the report "
              "builds no superiority row on a single measure, nor does it break the tie.")
    else:
        apart = [SEASON_LABELS[z] for z, x in cells.items() if len(set(x)) > 1]
        diverging = ", ".join(apart)
        cell_word = "cell" if len(apart) == 1 else "cells"
        print("3. **Neither correction dominates the other**: the measures do not put them in the same order "
              f"(in the {diverging} {cell_word} the measures choose different arms; the arms coming out best in "
              f"the measured cells: {', '.join(arms)}). The report prints the best arm per measure separately; "
              "there is no superiority row built on a single measure.")
    print("4. **The decomposition is the truth's make-up**, not where an arm's error is (Task 6 finding): "
          "the arms produce a single curve, there is no honest way to share the error out over the components.")
    print("5. **The phase ÷ window rule** was derived from the diagnosis note's AW24 decision day and applied to SS25 "
          "without being measured; the λ0 shares in DISCOVERY measure how much demand that rule sees in each "
          "season.")
    print(f"6. **The tail is light**: week {s(metrics.TAIL_WEEK)} after the launch and later, in "
          f"{season} path {s(MAIN_PATH)}, is only {pct_of(tail['weight_share'])} of the λ0 weight "
          f"({s(int(tail['n']))} group-week pairs). So the tail row is given **unweighted** and "
          "barely moves the pooled measure.")
    print("7. **The limit of exposure**: the stockout of the option's own sizes does not enter the exposure "
          "(that is the cell's own censoring) and substitution flow independent of exposure cannot be measured.")
    # The size claim is **not repeated** here: the number is printed in CONTROL and computed there. Writing an order
    # of magnitude here would be a second claim that cannot be compared with another line of the report.
    print("8. **The calibration is flat**: in CONTROL's α grid the gap between the best and the second (in TRY m and "
          "as a percentage) is printed there; the `rule` arm's α was chosen, not found.")
    e3_gaps = [diff(contribution_mtry(v, p, TOTAL, "E1"), contribution_mtry(v, p, TOTAL, "E3"), 2)
               for p in v.paths]
    e3_med = median(e3_gaps, 2)
    e3_same = sum(1 for x in e3_gaps if sign(x) == sign(e3_med))
    if sign(e3_med) == "-":
        print(f"8b. **Accuracy and money do not go the same way**: E3 is error-free by definition (in ACCURACY "
              f"WAPE 0) but in MONEY it is **below** E1 ({signed(e3_med, 2)} TRY m, "
              f"in the same direction on {s(e3_same)}/{s(len(e3_gaps))} paths). What this case measures is the "
              "question \"does reading the curve right make money in this decision chain\", and the measured "
              "answer is no; the money order cannot be derived from the accuracy order.")
    else:
        print(f"8b. **Accuracy and money**: E3's contribution gap is {signed(e3_med, 2)} TRY m "
              f"(in the same direction on {s(e3_same)}/{s(len(e3_gaps))} paths); whether the accuracy order and the "
              "money order agree cannot be derived from this single number, it is read with the table in MONEY.")
    print("9. **The money measurement is tied to Markdown calendar's `opt` arm**: the curve is injected there, "
          "the decision is made with that case's rule. In another decision chain (buy plan, RPT) the same curve "
          "produces different money; this report does not measure that.")
    print("10. **The paths are not a distribution**: the five demand paths are five draws of the same world, "
          "not a confidence interval. So the report prints the path median and on how many paths the direction is "
          "the same.")
    check(checks, "LIMITS/asymmetry·E0 under-forecasts",
          f"{season}: E0 phase 1 bias below 1 (under-forecast), E1 above",
          e0["bias_phase1"] < 1.0 < e1["bias_phase1"])
    check(checks, "LIMITS/tail·light", f"{season}: the tail λ0 share below 5%",
          tail["weight_share"] < 0.05)
    check(checks, "LIMITS/tail·unweighted numbers present",
          f"{season}: the tail row carries an unweighted median and mean",
          tail.get("median") is not None and tail.get("mean_abs") is not None)

    sub("narrative assumptions (definitions that do not come from the data)")
    for name, text in NARRATIVE_ASSUMPTIONS.items():
        print(f"  {name}: {text}")

    sub("conservation")
    instances, kinds, classes = conservation(checks, floor=not v.draft)
    breakdown = " · ".join(f"{s(classes[a])} {CLASSES[a]}" for a in CLASSES if a in classes)
    print(f"  {s(instances)} checks held ({s(kinds)} distinct conservation kinds, {s(instances)} instances): the "
          "internal consistency of the printed totals and ratios, cross sources (analysis.json ↔ "
          "game.json, accuracy row ↔ breakdown, cost record ↔ printed contributions), the run contracts, "
          "the same goods (the supply exactly equal across arms) and the value the calibration chose.")
    print(f"  The kinds' classes: {breakdown}. The whole kind count must **not be read as independent "
          f"identities**: only {s(classes.get('identity', 0))} of them compare two independently produced "
          "values.")
    print("  Class definitions:")
    for name, label in CLASSES.items():
        print(f"    {label}: {CLASS_DEFINITIONS[name]}")
    print(f"  Floor: at least {s(CHECK_KIND_FLOOR)} distinct kinds and {s(CHECK_FLOOR)} instances; the floor is "
          "enforced by `conservation()`, and if it does not hold the report is not printed. A kind runs in many "
          "cells (e.g. the coverage check on every accuracy row): so the count is two numbers.")
    print("  Every gap row can be recomputed by hand from two numbers printed in the same report "
          "(money two decimals TRY m, measure ratios three decimals).")


# ---------------------------------------------------------------------------
# Body and CLI
# ---------------------------------------------------------------------------

SECTIONS = [("DISCOVERY", discovery_section), ("ACCURACY", accuracy_section), ("SCENE", scene_section),
            ("DECOMPOSITION", decomposition_section), ("MONEY", money_section), ("CONTROL", control_section),
            ("LIMITS", limits_section)]


def body(v: ReportData) -> None:
    """Every section in order; the conservation count at the end of LIMITS (`AssertionError` if it fails).
    In a draft a section raising `Missing` is skipped and no conservation count is made."""
    print("Product life-cycle curve — v4 report. Source: output/game.json (python -m life_cycle_curve.game "
          "accuracy / money), output/analysis.json (python analysis.py), output/calibration.json, "
          f"output/{story.SCENE_NAME} (python -m life_cycle_curve.story).")
    print(f"Scale {v.scale}; arms {', '.join(ARMS)}; money arms {', '.join(MONEY_ARMS)} "
          f"(E0 is not a money arm: the naive route, not a recommendation to publish); consumer "
          f"`{constants.CONSUMER}`, control `{constants.CONTROL}`.")
    checks: list = []
    skipped = []
    for name, section in SECTIONS:
        heading(name)
        try:
            section(v, checks)
        except Missing as e:
            if not v.draft:
                raise
            print(f"  [missing: {'; '.join(e.items)}]")
            skipped.append(name)
    if v.draft:
        print(f"\nDRAFT: {s(len(v.missing))} missing or old inputs, {s(len(skipped))} sections skipped "
              "(this output cannot be a source for the articles):")
        for e in v.missing:
            print(f"  {e}")
        if "LIMITS" in skipped:
            return
        return
    conservation(checks)                 # in the strict mode the floor is enforced too


def report_path(setup, draft: bool = False) -> Path:
    """The report's file: `output/report.txt` in the strict mode, `output/report-draft.txt` in a draft. A draft
    **never** writes to the strict report's path (the number check reads it)."""
    return Path(setup.output) / (DRAFT_NAME if draft else REPORT_NAME)


def write(setup=None, draft: bool = False) -> str:
    """Produces the report, writes it to its file (`report_path`) and returns the text. If conservation does not
    hold `AssertionError`, if an input is missing `Missing` (in the strict mode) and **no file is written**.

    The write is atomic: first a temporary file, then `os.replace`. A half-written report would sit on the path the
    number check reads and approve every number in its surviving prefix; if the replace fails the earlier report
    stays as it was (`analysis.write`'s pattern)."""
    setup = setup or environment_module.setup()
    v = prepare(setup, draft=draft)
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        body(v)
    content = text.getvalue()
    target = report_path(setup, draft)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".{target.name}.{os.getpid()}.writing")
    try:
        temp.write_text(content, encoding="utf-8")
        os.replace(temp, target)
    finally:
        # If `os.replace` succeeded there is no temporary file; if it failed the leftover is deleted here
        # (otherwise every interrupted run leaves a PID-named file). `missing_ok`: both branches pass silently.
        temp.unlink(missing_ok=True)
    return content


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="report.py", description=__doc__.split("\n")[0])
    p.add_argument("--draft", action="store_true", help="a format check with missing or old inputs")
    p.add_argument("--small", action="store_true", help="the SMALL scale's outputs (always a draft)")
    a = p.parse_args(argv)
    # `game._setup` looks at `output/small` at the SMALL scale (where the grid writes); at FULL at `output`
    setup = game._setup("small") if a.small else environment_module.setup()
    draft = a.draft or a.small
    try:
        text = write(setup, draft=draft)
    except Missing as e:
        print("Missing:\n  " + "\n  ".join(e.items), file=sys.stderr)
        return 1
    except AssertionError as e:
        print(e, file=sys.stderr)
        return 1
    sys.stdout.write(text)
    print(f"\n({report_path(setup, draft)} written)", file=sys.stderr)
    if draft:
        print("DRAFT: this output cannot be a source for the articles; the number check rejects it.", file=sys.stderr)
    return 2 if draft else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
