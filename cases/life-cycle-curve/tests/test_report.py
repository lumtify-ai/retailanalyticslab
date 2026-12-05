"""The report (`report.py`) and the run-free analysis (`analysis.py`).

**Why the most important test in this file is that the checks bite.** Every number the six articles publish goes
through `output/report.txt`, and the number check only asks whether an article's number **appears in that file**:
if the report prints a wrong number the check approves it. The report's only defence is its own conservation
checks, so for every conservation family the report is shown to **fail** on a record broken on purpose
(`MUTATIONS`, `test_check_set_bites`): a check that can never fail is worse than no check, because it lends false
confidence to the published number.

The inputs are fake (`fake_report`): the 5-hour grid's `output/` is neither read nor **written** in a test; every
test writes to `tmp_path`.

Ported from the Turkish `tests/test_rapor.py`. The Turkish file also tests the case's number-check wrapper
(`sayi_denetimi.py`); that wrapper is not part of the report and its tests are not ported here.
"""

import json
import math
import re
import shutil
from pathlib import Path

import pytest
from markdown_calendar import game as md_game
from retail_analytics import number_check

import analysis
import fake_report as fr
import report
from life_cycle_curve import constants, game

CHECK_LINE = re.compile(r"([\d,]+) checks held \(([\d,]+) distinct conservation kinds, ([\d,]+) instances\)")
# **Quantity** patterns forbidden in the class definitions: a member count ("one of them two-sided", "three of
# them", "five of them") and an unmeasured proportional qualifier ("most", "some", "the bulk of"). The code
# computes neither; every hand-written quantity goes stale with the next kind. It is applied both to the dict's
# text and to the **printed** block itself: a qualifier can be added at the printing step too.
#
# The qualifier side matches **stems** where English inflects them (`mostly`, `majority`): a whole-word list let a
# form one letter away from the forbidden word through (Turkish round 6 review). The counted forms stay **whole
# words**: their parts ("one", "two") are legitimate on their own ("two separate record fields").
QUANTITY = re.compile(
    r"\b(?:(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+|half|none|all|both|each|only one)"
    r" of them|the whole of them|generally|usually|mostly|most of|the majority|majority of|some|some of"
    r"|a few|several|certain of|predominantly|largely|chiefly|the bulk|the greater part|a large part)\b",
    re.IGNORECASE)
NUMBER = r"[+−]?[\d,]*\.?\d+"


def _whole(text: str) -> int:
    return int(text.replace(",", ""))


def unformatted_numbers(text: str) -> list[str]:
    """The number runs of the report that break the English format (the shared check would count them as a
    "format" error: `1.234.567`, `12,34`, `1,234,56`). If the report printed them the right number in an article
    could not be found here."""
    return [m.group(1) for m in number_check.NUMBER.finditer(text) if not number_check.valid(m.group(1))]


@pytest.fixture
def setup(tmp_path):
    """A setup with its own `output`: the report writes there, the case's real `output` is not touched."""
    return md_game.Setup(scale="full", cache=tmp_path / "runs", output=tmp_path / "output",
                         learning=tmp_path / "learning")


@pytest.fixture
def ready(setup):
    """The fake inputs in place; `(setup, records)`."""
    return setup, fr.write(Path(setup.output), analysis_code=analysis.code_digest())


def get_text(setup) -> str:
    return report.write(setup)


# ---------------------------------------------------------------------------
# Format
# ---------------------------------------------------------------------------


def test_english_format(ready):
    """Thousands comma, decimal point; the minus sign is `−`. **Nowhere** in the report does the Turkish format
    (1.234.567 or 12,34) appear — if it did the number check would count it as a "format" error and the right
    number in an article could not be found in the report."""
    assert report.s(1234567) == "1,234,567"
    assert report.s(1234567.891, 2) == "1,234,567.89"
    assert report.s(-0.004, 2) == "0.00"                     # rounds to zero: no sign
    assert report.s(-3.25, 1) == "−3.3"                      # half up, typographic minus
    assert report.pct(65.102) == "65.10%"
    assert report.pct(-3.2, 1) == "−3.2%"
    assert report.pct_of(0.1234) == "12.34%"
    assert report.signed(2.5, 1) == "+2.5"
    setup, _ = ready
    text = get_text(setup)
    assert not unformatted_numbers(text), sorted(set(unformatted_numbers(text)))[:10]
    assert re.search(r"\d,\d{3}", text), "no thousands comma at all: the format would go untested"
    assert re.search(r"\d\.\d", text), "no decimal point at all"
    assert not re.search(r"[\d.,]-\d|-[\d,]+\.\d", text), "an ASCII hyphen in a number (the minus must be `−`)"


def test_section_names_and_order(ready):
    """The sections are the six the plan names plus SCENE, in this order (the articles refer to them by name).

    SCENE comes **after ACCURACY**: the reason for the scene's subcategory (F4) is ACCURACY's `arm × subcategory`
    table and SCENE's preface refers back to it."""
    assert [name for name, _ in report.SECTIONS] == ["DISCOVERY", "ACCURACY", "SCENE", "DECOMPOSITION", "MONEY",
                                                     "CONTROL", "LIMITS"]
    setup, _ = ready
    text = get_text(setup)
    places = [text.index(f"=== {name} ===") for name, _ in report.SECTIONS]
    assert places == sorted(places)


# ---------------------------------------------------------------------------
# Conservation
# ---------------------------------------------------------------------------


def test_checks_hold(ready):
    """With a fake but internally consistent grid record every check holds; the report is written to
    `output/report.txt` and more checks than the floor are run."""
    setup, _ = ready
    text = report.write(setup)
    path = Path(setup.output) / report.REPORT_NAME
    assert path.is_file() and path.read_text(encoding="utf-8") == text
    m = CHECK_LINE.search(text)
    assert m, "no conservation count printed"
    held, kinds, instances = (_whole(x) for x in m.groups())
    assert held == instances, "the two printed instance counts must be the same"
    assert instances >= report.CHECK_FLOOR, f"only {instances} conservation instances"
    # **Exact** equality: the kind count is a property of the code, a conservation family must not vanish
    # silently. This claim runs without `output/` too (on a clean checkout the real-data tests are skipped).
    assert kinds == report.CHECK_KIND_COUNT, (kinds, report.CHECK_KIND_COUNT)
    assert report.CHECK_KIND_FLOOR < report.CHECK_KIND_COUNT


def test_draft_does_not_overwrite_the_real_report(ready, monkeypatch, capsys):
    """**Finding 1.** `output/report.txt` is the folder's single source of truth: the number check looks for every
    number of the articles there. `--draft` produces an output that passes over sections with "[missing: …]" and
    **cannot** be a source for the articles; writing it to the same path would mislead the check silently (a number
    surviving in the draft passes, a skipped section's number fails for the wrong reason). So the draft writes to
    `report-draft.txt` and **does not overwrite** the clean report."""
    setup, _ = ready
    clean = report.write(setup)
    real = Path(setup.output) / report.REPORT_NAME
    (Path(setup.output) / "analysis.json").unlink()            # fall into draft mode
    draft = report.write(setup, draft=True)
    assert "DRAFT" in draft
    assert real.read_text(encoding="utf-8") == clean, "the draft overwrote the clean report"
    assert (Path(setup.output) / report.DRAFT_NAME).read_text(encoding="utf-8") == draft
    # The CLI names the draft's path too, not the real report's
    monkeypatch.setattr(report.environment_module, "setup", lambda *a, **k: setup)
    assert report.main(["--draft"]) == 2
    err = capsys.readouterr().err
    assert report.DRAFT_NAME in err and f"{report.REPORT_NAME} written" not in err


def test_empty_window_share_says_what_it_is(ready, monkeypatch):
    """**Finding 5.** The empty-window bound is a **group** share, not the λ0 share dropped from the pooled ratio
    (the record does not carry that share). Both the printed note and the check message must say so, otherwise
    the reader takes the 5% for a weight share."""
    setup, _ = ready
    text = report.write(setup)
    block = _block(text, "DISCOVERY", "the demand the phase ÷ window rule sees")
    assert "group **count**" in block and "λ0" in block
    checks = _check_list(setup, monkeypatch)
    messages = [m for t_, m, _o, _s in checks if "empty-window" in t_]
    assert messages, "the empty-window check did not run"
    for m in messages:
        assert "NOT the λ0 share" in m, m


def test_report_is_written_atomically(ready, monkeypatch):
    """**Finding 3.** A half-written report sits on the path the number check reads and approves **every** number in
    its surviving prefix. So the write goes to a temporary file and is replaced (`analysis.py`'s pattern): if the
    replace fails the earlier report stays **as it was**.

    Task 7's M23 stayed "unobserved" for exactly this reason: no test ran an interrupted write."""
    setup, _ = ready
    before = report.write(setup)
    target = Path(setup.output) / report.REPORT_NAME
    assert not list(target.parent.glob(".*writing*")), "a temporary file left over from a clean run"

    calls = []

    def failing(source, destination):
        calls.append((source, destination))
        raise OSError("replace interrupted (fake)")

    monkeypatch.setattr(report.os, "replace", failing)
    with pytest.raises(OSError):
        report.write(setup)
    assert calls, "the write does not go through a replace (it writes straight to the final path)"
    assert target.read_text(encoding="utf-8") == before, "the interrupted write broke the earlier report"
    assert not list(target.parent.glob(".*writing*")), "the interrupted write left its PID-named temporary file"


def _best_table(text: str, season: str) -> dict:
    """The report's "best arm per measure" table: measure label → arm (as printed)."""
    block = _block(text, "ACCURACY", f"best arm per measure — {season}")
    out = {}
    for line in block.splitlines():
        p = line.split()
        if len(p) >= 3 and p[-2].split("=")[-1].strip() in report.ARMS:
            # On a tie the cell can be "E2a = E2b": the label is not everything before the last number
            arm_part = []
            while p and (p[-1] == "=" or p[-1] in report.ARMS or re.fullmatch(NUMBER, p[-1])):
                arm_part.insert(0, p.pop())
            out[" ".join(p)] = " ".join(arm_part[:-1])
    return out


def _best_sentence(text: str, season: str) -> dict:
    """The `label → arm` pairs in the same block's **sentence**."""
    block = _block(text, "ACCURACY", f"best arm per measure — {season}")
    line = [x for x in block.splitlines() if "Best arm per measure:" in x]
    assert line, block
    body = line[0].split("Best arm per measure:", 1)[1].split(". ")[0]
    return {p.split(" → ")[0].strip(): p.split(" → ")[1].strip() for p in body.split(" · ")}


def test_reading_sentence_derived_from_the_numbers(setup):
    """**Finding 2 (round 1) + finding 1 (round 2).** "The order changes with the measure" and "neither correction
    dominates the other" are true for today's real measurement, but printed as **fixed text** they do not come
    from the data — the same flaw as a check that cannot fail.

    Three cells are run and in each ACCURACY's cell sentence and LIMITS' item 3 must **agree** with each other:

    (a) in every cell the best of the four measures is the same arm and the two seasons choose **the same** arm;
    (b) every cell agrees within itself but the two seasons choose **different** arms (round 2's finding: the old
        code printed "the measures do not put them in the same order" in LIMITS here, while ACCURACY said "the best
        of all four measures is the same arm" in both cells — two contradicting sentences in one report);
    (c) the measures diverge in a cell."""
    expected = {
        "same": ("in every measured cell the best of all four measures is the same arm", True),
        "season": ("in every cell the four measures choose the same arm, but the cells choose different arms",
                   True),
        "measure": ("the measures do not put them in the same order", False),
    }
    # A fourth cell is tested separately: only ONE season diverges, the other agrees. LIMITS' message must name
    # only the diverging season (a branch added in round 3 that no cell ran before).
    fr.write(Path(setup.output), analysis_code=analysis.code_digest(), measures_differ="AW24")
    mixed = report.write(setup)
    assert len(set(_best_table(mixed, "AW24").values())) > 1
    assert len(set(_best_table(mixed, "SS25").values())) == 1
    item = [x for x in mixed.split("=== LIMITS ===")[1].splitlines() if x.startswith("3.")][0]
    assert "do not put them in the same order" in item and "AW24" in item and "SS25" not in item, item
    for cell, (phrase, single_in_cell) in expected.items():
        fr.write(Path(setup.output), analysis_code=analysis.code_digest(),
                 measures_differ=(cell == "measure"), seasons_differ=(cell == "season"))
        text = report.write(setup)
        choices = {}
        for season in ("AW24", "SS25"):
            table = _best_table(text, season)
            assert len(table) == len(report.BEST_CRITERIA), (season, table)
            # The sentence's pairs match the table's rows ONE TO ONE: the labels must match by name, not by
            # position (if the measure order changes this breaks)
            assert _best_sentence(text, season) == table, (cell, season, table)
            choices[season] = table
            single = len(set(table.values())) == 1
            assert single is single_in_cell, (cell, season, table)
            sentence = _block(text, "ACCURACY", f"best arm per measure — {season}")
            assert ("the best of all four measures is the same arm" in sentence) is single, (cell, season)
            assert ("The order changes with the measure" in sentence) is not single, (cell, season)
        # The fixture really builds the cell asked for
        arm_set = {k for x in choices.values() for k in x.values()}
        assert (len(arm_set) == 1) is (cell == "same"), (cell, arm_set)
        # LIMITS item 3 says the per-cell agreement, not the difference between the seasons
        limits = text.split("=== LIMITS ===")[1].lower()
        assert phrase in limits, (cell, limits[:1200])
        for other, (other_phrase, _h) in expected.items():
            if other != cell:
                assert other_phrase not in limits, (cell, other)


def _check_list(setup, monkeypatch) -> list:
    """The check entries the report collected (as at the first `conservation` call)."""
    caught: list = []
    original = report.conservation

    def watching(checks, **kw):
        if not caught:
            caught.extend(checks)
        return original(checks, **kw)

    monkeypatch.setattr(report, "conservation", watching)
    report.write(setup)
    return caught


def test_no_comparison_with_itself(ready, monkeypatch):
    """**Finding 4.** The "same across arms" checks run against a base; if the loop includes the base too that
    instance compares the arm **with itself** and can never fail. The base arm must not be an instance."""
    setup, _ = ready
    checks = _check_list(setup, monkeypatch)
    across = [(kind, text) for kind, text, _ok, _class in checks if "same across arms" in kind]
    assert across, "no across-arms check ran"
    for kind, text in across:
        arm = text.split(":")[0].split()[-1]
        base = report.MONEY_ARMS[0] if kind.startswith("MONEY/") else report.ARMS[0]
        assert arm != base, f"{kind} · {text}"


def test_check_count_classes(ready, monkeypatch):
    """**Finding 4.** The printed count must not read as "123 independent checks": the kinds are printed split
    into their classes (identity, tripwire, record check, finding) and the class counts give the kind count."""
    setup, _ = ready
    checks = _check_list(setup, monkeypatch)
    assert {class_ for _t, _m, _o, class_ in checks} <= set(report.CLASSES), "an unknown check class"
    # No **ghost name** in the class sets: a typo makes a check an `identity` silently
    ran = {t for t, _m, _o, _s in checks}
    for name, members in (("TRIPWIRE", report.TRIPWIRE), ("RECORD_CHECKS", report.RECORD_CHECKS),
                          ("FINDINGS", report.FINDINGS), ("REINFORCEMENTS", report.REINFORCEMENTS)):
        ghost = members - ran - {"DECOMPOSITION/log share·no share without a fall"}
        assert not ghost, f"kinds in {name} that never ran: {sorted(ghost)}"
    sets = (report.TRIPWIRE, report.RECORD_CHECKS, report.FINDINGS, report.REINFORCEMENTS)
    for i, a in enumerate(sets):
        for b in sets[i + 1:]:
            assert not (a & b), sorted(a & b)
    text = (Path(setup.output) / report.REPORT_NAME).read_text(encoding="utf-8")
    kind_count = len({t for t, _m, _o, _s in checks})
    class_kinds = {}
    for t, _m, _o, class_ in checks:
        class_kinds.setdefault(class_, set()).add(t)
    assert sum(len(x) for x in class_kinds.values()) == kind_count
    assert set(class_kinds) == set(report.CLASSES), "every class must be in the printed count"
    for class_, kinds in class_kinds.items():
        assert f"{report.s(len(kinds))} {report.CLASSES[class_]}" in text, (class_, len(kinds))
    # The class counts match the **running** members of the module's sets one to one: a branch closing silently
    # (e.g. tripwires counted as identities) inflates the count and fails here
    assert len(class_kinds["tripwire"]) == len(report.TRIPWIRE & ran)
    assert len(class_kinds["record"]) == len(report.RECORD_CHECKS & ran)
    assert len(class_kinds["finding"]) == len(report.FINDINGS & ran)
    assert len(class_kinds["reinforcement"]) == len(report.REINFORCEMENTS & ran)
    assert len(class_kinds["identity"]) == kind_count - sum(len(k & ran) for k in sets)
    # The "independent identity" count is NOT all the kinds: the report must say so plainly
    assert "not be read as independent identities" in text
    assert len(class_kinds["identity"]) < kind_count


def _legend(text: str) -> dict:
    """The report's `Class definitions:` block: printed class label → definition."""
    block = text.split("Class definitions:")[1].split("\n  Floor:")[0]
    out = {}
    for line in block.splitlines():
        if line.startswith("    ") and ":" in line:
            label, definition = line.strip().split(":", 1)
            out[label.strip()] = definition.strip()
    return out


def test_check_legend_defines_every_class(ready):
    """**Round 4 Important.** The count line prints the class names; that is the only text the reader has. Every
    printed class's **definition** must be in the report too, and every defined class must be in the count. The
    old paragraph described four classes while the line counted five, and it defined the tripwire as "one-sided" —
    whereas `CONTROL/calibration·not at the grid edge` is a two-sided bound."""
    setup, _ = ready
    text = report.write(setup)
    legend = _legend(text)
    assert set(legend) == set(report.CLASSES.values()), (sorted(legend), sorted(report.CLASSES.values()))
    m = CHECK_LINE.search(text)
    count = text[m.end():].split("Class definitions:")[0]
    counted = {label for label in report.CLASSES.values() if label in count}
    assert counted, count
    assert counted <= set(legend), counted - set(legend)
    # A class definition must claim no **quantity**: neither a member count nor a proportional qualifier; the code
    # computes neither and every hand-written quantity goes stale. Round 3 said "all one-sided" (wrong), round 4
    # "one two-sided" (wrong again) and the test had **nailed down** that wrong sentence; round 5 said "most
    # one-sided" — true today, but not computed. The ban applies to the **printed** block too: the qualifier may
    # have been added at the printing step, not in the dict.
    for name, definition in report.CLASS_DEFINITIONS.items():
        assert not QUANTITY.search(definition), (name, QUANTITY.search(definition).group(0), definition)
    for label, definition in legend.items():
        assert not QUANTITY.search(definition), (label, QUANTITY.search(definition).group(0), definition)
    # Neither of the two refuted sentences is there
    assert "a one-sided range" not in text
    assert "one of them two-sided" not in text and "one of them **two-sided**" not in text
    # Two-sidedness must still be **explained** (without counting)
    assert "two-sided" in legend[report.CLASSES["tripwire"]]
    # The `reinforcement` definition must tell the implied-but-stricter idea; the measured window is **not
    # printed** (its two members' windows are four orders of magnitude apart and in different units)
    assert "implied" in legend[report.CLASSES["reinforcement"]]
    assert "2·10" not in legend[report.CLASSES["reinforcement"]]


def test_check_floor_is_enforced():
    """**Finding 9.** The floor is inside `conservation()`: if the kind or instance count falls the report is not
    printed. It must be the report's own rule, not a test's claim (a report losing half its kinds must not print
    silently)."""
    few = [(f"kind{i}", "cell", True, "identity") for i in range(5)]
    with pytest.raises(AssertionError) as error:
        report.conservation(few)
    assert "floor" in str(error.value).lower()
    assert report.CHECK_KIND_FLOOR >= 120 and report.CHECK_FLOOR >= 120


def test_calibration_with_equal_totals_chooses_no_arm(setup):
    """**Round 4.** The best of the calibration grid was chosen with `max`: if the two printed totals are **equal**
    the first row is taken silently, then the `chosen best row` check compares that choice with the record's raw
    α — either an unverifiable "the best (α) and the second (β)" sentence or a false alarm. The tie is measured at
    the printed place and **said**."""
    cal = fr.calibration_record()
    # Make 1.25's total equal to 1.0's **at the printed place** (the raw values stay apart)
    cal["rule"]["table"][3]["total"] = cal["rule"]["table"][2]["total"] + 1_000.0
    fr.write(Path(setup.output), analysis_code=analysis.code_digest(), calibration=cal)
    text = report.write(setup)
    control = text.split("=== CONTROL ===")[1]
    assert "**equal** at the printed place" in control, control[:2500]
    # The chosen value is among the equals: the check must not raise a false alarm (the report printed)
    assert "checks held" in text


def test_calibration_edge_is_recomputed(setup):
    """**Finding 6.** "The chosen value is not at the edge of the grid" is a claim to publish; instead of trusting
    the record's boolean it is recomputed from the printed grid. The record's boolean must agree as well."""
    cal = fr.calibration_record()
    cal["rule"]["table"] = cal["rule"]["table"][:3]      # 0.6 · 0.8 · 1.0 → the chosen 1.0 is now an EDGE
    fr.write(Path(setup.output), analysis_code=analysis.code_digest(), calibration=cal)
    with pytest.raises(AssertionError) as error:
        report.write(setup)
    assert "not at the grid edge" in str(error.value), error.value


def test_broken_total_is_caught(ready):
    """The test the brief names: if a contribution in `totals` is broken by hand the check fails and the report is
    **not written** (a half or wrong report cannot be a source for the articles)."""
    setup, _ = ready
    fr.write(Path(setup.output), broken="money_total_contribution", analysis_code=analysis.code_digest())
    with pytest.raises(AssertionError) as error:
        report.write(setup)
    assert "MONEY" in str(error.value)
    assert not (Path(setup.output) / report.REPORT_NAME).exists()


@pytest.mark.parametrize("mutation", sorted(fr.MUTATIONS))
def test_check_set_bites(setup, mutation):
    """**The whole check set has teeth** (standing rule K-A): for every check family a value in the record is
    broken and the report is shown to fail naming that section. If a family passes here silently that check can
    never fail and must be deleted."""
    fr.write(Path(setup.output), broken=mutation, analysis_code=analysis.code_digest())
    with pytest.raises((AssertionError, report.Missing)) as error:
        report.write(setup)
    expected = fr.MUTATIONS[mutation][1]
    assert expected in str(error.value), f"{mutation}: {expected} not named — {error.value}"
    assert not (Path(setup.output) / report.REPORT_NAME).exists(), "a broken report was written to disk"


def test_equality_claims_print_their_band(ready):
    """**Round 5, reader items 1 and 3.** If a line says "A = B" but the two printed numbers visibly differ
    (because of rounding), the reader reads the report as contradicting itself. Every block claiming an equality
    must **print** its band:

    * in the `contribution gap = revenue gap` table the printed pairs can diverge by 0.01 TRY m (three pairs
      diverge in the measured record) — the band is 0.02 TRY m;
    * the `log shares of the fall` heading says "summing to 1", the printed total can be 1.001 — the band is 0.002.
    """
    setup, _ = ready
    text = report.write(setup)
    block = _block(text, "MONEY", "contribution gap = revenue gap")
    assert report.s(report.diff_band(2), 3) in block, block[:900]
    log_block = _block(text, "DECOMPOSITION", "log shares of the fall")
    assert "0.002" in log_block, log_block[:600]


def _last_numbers(block: str, prefix: str, count: int) -> list[list[float]]:
    """The **last `count`** numbers of every data line of the block opening with `prefix` (words counted as numbers
    such as the "1"/"2" in a phase name come first; the table's numbers are at the end of the line)."""
    out = []
    for line in block.splitlines():
        if line.startswith("  " + prefix):
            numbers = [_number(x) for x in line.split() if re.fullmatch(NUMBER, x)]
            assert len(numbers) >= count, line
            out.append(numbers[-count:])
    assert out, f"no line with {prefix}:\n{block}"
    return out


def check_decomposition_products(text: str) -> None:
    """Rebuilds the `product` and `non-life multiplier` columns of the `the truth's make-up` blocks **from the
    printed cells**, with the arithmetic a reader would do. Run with both the fake and the REAL record: on the fake
    record the components may not land on a rounding edge and then this check does not tell apart an
    implementation printing the raw values (measured: the `non-life` mutation passes silently on the fake record
    and fails on the real one)."""
    # The section preface must **scope** the identity: the band is given by the block two lines later, but the
    # reading order is preface → table, i.e. the preface cannot claim an identity without its band (round 6, R33)
    preface = text.split("=== DECOMPOSITION ===")[1].split("\n---")[0]
    assert "the actual ratio itself **on the raw values**" in preface, preface
    block = _block(text, "DECOMPOSITION", "the truth's make-up — path")
    assert report.s(report.PRINTED_PRODUCT_BAND, 3) in block, block[:800]
    n = len(report.referee.TREND_COMPONENTS)
    division = 0.0
    for season in ("AW24", "SS25"):
        for row in _last_numbers(block, season, n + 3):
            actual, cells, product, non_life = row[0], row[1:1 + n], row[-2], row[-1]
            named = dict(zip(report.referee.TREND_COMPONENTS, cells))
            assert product == report.rnd(math.prod(cells), 3), row
            assert non_life == report.rnd(
                math.prod(v for a, v in named.items() if a not in report.NON_LIFE_EXCLUDED), 3), row
            assert abs(product - actual) <= report.PRINTED_PRODUCT_BAND, row
            # How far the reader's `actual ÷ (life × static)` division departs from this column
            denominator = named["life"] * named["static"]
            division = max(division, abs(report.rnd(actual / denominator, 3) - non_life))
    # The block **prints** that divergence and the printed number can be rebuilt from the rows (round 6 finding 2:
    # the sentence had no band and the reader's division exceeded the 0.002 window on two rows)
    assert "the largest divergence measured" in block, block[:900]
    assert f"in this block is {report.s(division, 3)} " in block, (report.s(division, 3), block[:900])
    assert division > report.PRINTED_PRODUCT_BAND, (division, "the division window must be wider than the "
                                                              "product window, otherwise the sentence has no reason")
    # The subcategory block follows the same rule (no `non-life` column there)
    sub_block = _block(text, "DECOMPOSITION", "the truth's make-up × subcategory")
    for row in _last_numbers(sub_block, "AW24", n + 2):
        assert row[-1] == report.rnd(math.prod(row[1:1 + n]), 3), row
        assert abs(row[-1] - row[0]) <= report.PRINTED_PRODUCT_BAND, row


def test_decomposition_products_built_from_the_printed_cells(ready):
    """**Round 5 hand-over (b) and (c).** `product` was the product of the raw components: a reader multiplying the
    six printed cells found another number on three rows of four. The `non-life multiplier` had no definition in
    the report at all and could not be derived from the printed row. Both are now built from the printed cells."""
    setup, _ = ready
    check_decomposition_products(report.write(setup))


# ---------------------------------------------------------------------------
# SCENE
# ---------------------------------------------------------------------------


def _scene_table(block: str, headings: list[str]) -> list[list[float]]:
    """The data rows of the block's table (the rows after the heading row that carry numbers)."""
    lines = block.splitlines()
    i = [n for n, x in enumerate(lines) if x.split() == headings][0]
    out = []
    for line in lines[i + 1:]:
        p = line.split()
        if not p or not re.fullmatch(NUMBER, p[0]):
            break
        out.append([_number(x) for x in p if re.fullmatch(NUMBER, x)])
    return out


def test_scene_weekly_table_carries_its_own_arithmetic(ready):
    """**The line of this section that bites hardest.** The weekly table says "excess = E1 − actual" and prints the
    `excess` column **from the record** (printing the report's own subtraction would make the column consistent
    by definition and empty the claim). The gap built from the two printed cells must be that column itself: a gap
    rounded from the raw values comes out visibly different (in the measured report week 16: raw 0.6125 → 0.613,
    with the printed cells 0.815 − 0.203 = 0.612; in the fixture the same split is in week 4). The cell summary
    must be buildable from the weeks too."""
    setup, _ = ready
    text = report.write(setup)
    block = _block(text, "SCENE", "the scene's phase 2 weeks")
    headings = ["week", "in-stock", "days", "E1", "ratio", "actual", "ratio", "excess", "excess", "expected",
                "units"]
    rows = _scene_table(block, headings)
    assert len(rows) >= 3, block
    for week, days, e1, actual, excess, units in rows:
        assert excess == report.diff(actual, e1, 3), (week, e1, actual, excess)
        assert days == report.rnd(days, 0), (week, days, "in-stock days must be printed as a whole number")
        assert units >= 0
    # The two ratios of the summary block can be built from the weeks (day-weighted / plain mean)
    summary = _block(text, "SCENE", "scene: identity and summary")
    e1_summary = [float(x.split()[-1].replace(",", ""))
                  for x in summary.splitlines() if x.strip().startswith("E1 ratio")][0]
    actual_summary = [float(x.split()[-1].replace(",", ""))
                      for x in summary.splitlines() if x.strip().startswith("actual ratio")][0]
    days = [r[1] for r in rows]
    weighted = sum(g * r[3] for g, r in zip(days, rows)) / sum(days)
    plain = sum(r[2] for r in rows) / len(rows)
    assert abs(weighted - actual_summary) <= report.RATIO_MEAN_BAND, (weighted, actual_summary)
    assert abs(plain - e1_summary) <= report.RATIO_MEAN_BAND, (plain, e1_summary)
    # The block **prints** its band (every block claiming an equality prints its band)
    assert report.s(report.RATIO_MEAN_BAND, 3) in block, block[:900]


def test_scene_candidate_list_printed_and_order_rebuildable(ready):
    """That the scene is "the head of the candidate list" is pinned by a check; the **reader** must see it too: the
    candidate list is printed and its `excess` column is built from the list's own two ratios, i.e. the order can
    be rebuilt by hand. The scene is the first row."""
    setup, records = ready
    text = report.write(setup)
    block = _block(text, "SCENE", "candidate list")
    scene = records["scene"]["scene"]
    rows = _scene_table(block, ["rank", "option", "name", "store", "week", "of", "the", "largest", "excess",
                                "E1", "ratio", "actual", "ratio", "excess", "excess", "expected", "units"])
    assert len(rows) == len(records["scene"]["candidates"]), block
    # The order itself: the `excess` column is built from the record's two ratios, so its being **descending** is
    # the claim of the record's order (a record with a broken order fails here)
    excesses = [row[4] for row in rows]
    assert excesses == sorted(excesses, reverse=True), excesses
    first = [x for x in block.splitlines() if x.strip().startswith("1 ")][0]
    assert scene["option_id"] in first and scene["store_id"] in first, first
    # The first candidate's computed excess is the excess the summary block prints **from the record**: two
    # separate blocks, two separate origins (the candidate list's ratios ↔ the chart row's `excess` field)
    summary = _block(text, "SCENE", "scene: identity and summary")
    summary_excess = [_number(x.split()[-1]) for x in summary.splitlines()
                      if x.strip().startswith("excess (E1 − actual)")][0]
    assert excesses[0] == summary_excess, (excesses[0], summary_excess)


def test_scene_says_the_excess_changes_with_the_store(ready, monkeypatch):
    """**Review C1.** The section said "the measured excess is the same at option-wave level; the store only
    changes the scale", while the same section's option block prints the excess as a range: in `story._measure`
    `e1_ratio` comes from the curve (option-wave level), `actual_ratio` from the cell, i.e. `excess` changes with
    the store. The report now says what is measured: the `E1 ratio` is the same in all the option's stores (a
    check), what changes is the `actual ratio`, and the candidate row is the option's **largest** cell. The
    order's scale is printed too: the within-option spread against the gap between candidates 1 and 2."""
    setup, records = ready
    text = report.write(setup)
    section = text.split("=== SCENE ===")[1].split("\n=== ")[0]
    for forbidden in ("excess is the same at option-wave level", "the store only changes the scale",
                      "The store does not change the scene",
                      # **Re-review 2.** That cell is **one** of the option's cells (the one with the largest
                      # excess); "not a cell of the option" is just as wrong.
                      "not a cell of the option"):
        assert forbidden not in section, forbidden
    opt = records["scene"]["location"]["option"]
    spread = report.diff(opt["min_excess"], opt["max_excess"], 3)
    assert spread > 0, "no within-option spread in the fixture: C1 cannot be tested"
    candidates = records["scene"]["candidates"]
    candidate_gap = report.diff(candidates[1]["e1_ratio"] - candidates[1]["actual_ratio"],
                                candidates[0]["e1_ratio"] - candidates[0]["actual_ratio"], 3)
    assert report.ratio3(spread) in section, (spread, section[:400])
    assert report.ratio3(candidate_gap) in section, (candidate_gap, section[:400])
    # The ratio is **the larger divided by the smaller** and the conclusion depends on the branch: in the fixture
    # the gap exceeds the spread (0.018 ↔ 0.009), in the measured report the opposite (0.001 ↔ 0.033)
    times = report.ratio(max(spread, candidate_gap), min(spread, candidate_gap), 3, 3)
    assert f"{report.s(times, 0)} times" in section, (times, section)
    scale = [x for x in section.splitlines() if "The order's scale" in x]
    assert len(scale) == 1, section
    if report.rnd(candidate_gap, 3) > report.rnd(spread, 3):
        assert "**exceeds**" in scale[0] and "**within**" not in scale[0], scale[0]
    else:
        assert "**within**" in scale[0] and "**exceeds**" not in scale[0], scale[0]
    # That the `E1 ratio` is constant within the option is tested by a **check**
    checks = _check_list(setup, monkeypatch)
    kinds = {t for t, _m, _o, _s in checks}
    assert "SCENE/location·the option's E1 ratio same across stores" in kinds, sorted(
        t for t in kinds if t.startswith("SCENE/location"))


def test_scale_phrase_measures_every_branch():
    """**Re-review 1.** The "order's scale" sentence had two flaws: (a) if the gap between candidates 1 and 2
    rounded to 0.000 the sentence was **not printed at all** — i.e. the explanation C1 fixed vanished silently;
    (b) the conclusion (`the order is an option choice`) was printed in both branches of its own comparison, and
    the ratio was divided the wrong way round as well (in the fixture spread 0.009, gap 0.018, it printed "the
    spread is 1 times the gap"). Every branch says what was measured."""
    within = report._scale_phrase(0.033, 0.001)
    assert "33 times" in within and "**within**" in within and "**exceeds**" not in within
    exceeds = report._scale_phrase(0.009, 0.018)
    assert "2 times" in exceeds and "**exceeds**" in exceeds and "**within**" not in exceeds
    tie = report._scale_phrase(0.033, 0.0)
    assert "0.000" in tie and "tie-break" in tie and "times" not in tie
    single = report._scale_phrase(0.033, None)
    assert "a single row" in single and "times" not in single
    # With the spread zero at the printed place no ratio can be built: no division, the measured thing is written
    no_spread = report._scale_phrase(0.0, 0.018)
    assert "times" not in no_spread and "zero" in no_spread


def test_scene_scale_sentence_printed_even_when_the_candidate_gap_is_zero(setup):
    """**Re-review 1.** C1's explanation must be printed in every scene: even if candidates 1 and 2 are equal at
    the printed place the spread and the gap are visible, the sentence only changes its **branch**."""
    records = fr.write(Path(setup.output), analysis_code=analysis.code_digest())
    sh = records["scene"]
    sh["candidates"][1]["e1_ratio"] = sh["candidates"][0]["e1_ratio"]
    sh["candidates"][1]["actual_ratio"] = sh["candidates"][0]["actual_ratio"]
    (Path(setup.output) / report.story.SCENE_NAME).write_text(
        json.dumps(sh, ensure_ascii=False, indent=1), encoding="utf-8")
    text = report.write(setup)
    block = _block(text, "SCENE", "candidate list")
    assert "The order's scale" in block, block
    assert "tie-break" in block, block
    opt = sh["location"]["option"]
    assert report.ratio3(report.diff(opt["min_excess"], opt["max_excess"], 3)) in block


def test_scene_kind_count_log_states_todays_number():
    """**Re-review 3.** `report.py`'s rule: every rise in the kind count is justified in the log comment above the
    line ("changing it is a deliberate act"). The comment went stale and contradicted the line (it said
    `131 → 152` while the line said 154)."""
    before = Path(report.__file__).read_text(encoding="utf-8").split("CHECK_KIND_COUNT = ")[0]
    log = before[before.rindex("# 131"):]           # the log block of the kind count
    assert str(report.CHECK_KIND_COUNT) in log, log


def test_scene_mandatory_check_says_what_it_does(ready, monkeypatch):
    """**Review I1.** The section said "the record carries the scene as two copies produced two separate ways";
    in `story.record` the derivation is **one**, the readings are two (`candidates[0]` and the chart row found with
    its ids), i.e. that check is right by construction on the writing side and fails only on an old or
    hand-edited JSON. Two consequences: (a) the report must say what the check does and what catches measurement
    drift (a `data` test); (b) the kind's class is `record check`, not `identity` — otherwise the printed "compares
    two independently produced values" count is inflated."""
    setup, _ = ready
    text = report.write(setup)
    section = text.split("=== SCENE ===")[1].split("\n=== ")[0]
    assert "produced two separate ways" not in section
    assert "test_scene_record_carries_the_first_candidate" in section, section[:1200]
    assert "hand-edited" in section, section[:1200]
    # **Re-review 4.** That test compares dict equality, not byte equality; and being marked `data` it is
    # skipped on a clean copy. When a guarantee shown as the only thing catching drift does **not run** must be
    # printed too (I1's own logic).
    assert "byte by byte" not in section
    assert "LUMODA_V4_DB" in section, section[:1600]
    assert "skipped" in section, section[:1600]
    kind = "SCENE/scene·head of the candidate list"
    assert kind in report.RECORD_CHECKS, "the mandatory check must be classed as a record check"
    assert report.check_class(kind) == "record"


def test_scene_says_the_lam0_division_itself(ready):
    """**Review I2.** The `phase 2 λ0` row invites the reader to the division `(phase 2 λ0 ÷ days) ÷ (window λ0 ÷
    days)`, but that division does not give the printed `actual ratio`: the ratios are measured on λ0's **trend**
    component, the λ0 rows give the size of the demand. The report must print the division's result and the
    measured divergence itself."""
    setup, records = ready
    text = report.write(setup)
    section = text.split("=== SCENE ===")[1].split("\n=== ")[0]
    scene = records["scene"]["scene"]
    lam0_ratio = report.rnd((report.rnd(scene["phase2_lam0"], 1) / report.rnd(scene["phase2_days"], 0))
                            / (report.rnd(scene["window_lam0"], 1)
                               / report.rnd(scene["window_days"], 0)), 3)
    assert report.ratio3(lam0_ratio) in section, (lam0_ratio, section)
    divergence = abs(lam0_ratio - report.rnd(scene["actual_ratio"], 3))
    assert report.s(divergence, 4) in section, (divergence, section)
    assert "trend" in section and "lam0_trend" in section
    # **Re-review 6.** If the division cannot be built (a printed denominator zero) the comparison `None > band`
    # would raise `TypeError`: the guard written was not used. Now it really guards.
    unbuildable = report._lam0_phrase(dict(scene, phase2_days=0.0))
    assert "cannot be built" in unbuildable, unbuildable
    assert report._lam0_phrase(scene) in section


def test_scene_count_labels_say_count(ready):
    """**Review I3.** `weeks with E1 above the truth  7` is a **count**, but the label reads like a week number and
    two lines above "window weeks 7–10" is printed. The number check cannot catch it (7 ≤ 10). The labels must
    say they are counts."""
    setup, _ = ready
    text = report.write(setup)
    summary = _block(text, "SCENE", "scene: identity and summary")
    labels = [x.strip() for x in summary.splitlines() if x.startswith("  ") and "week" in x]
    counts = [x for x in labels if "with E1 above the truth" in x or "measured phase 2 weeks" in x]
    assert len(counts) == 2, labels
    for line in counts:
        assert line.startswith("number of"), line


def test_scene_prints_the_fragile_checks_and_the_blast_radius(ready, monkeypatch):
    """**Review I4.** Four checks are tied to the scene's present shape (a single out-of-stock week in phase 2
    drops two of them, a split between the raw and the printed argmax/sign the other two) and when one fails the
    **whole** `output/report.txt` is not printed, because `conservation()` raises. The report must say so by
    name; the names are printed from the code so the list does not go stale, and every name is shown to run."""
    setup, _ = ready
    text = report.write(setup)
    section = text.split("=== SCENE ===")[1].split("\n=== ")[0]
    assert len(report.SCENE_FRAGILE_KINDS) == 4, report.SCENE_FRAGILE
    checks = _check_list(setup, monkeypatch)
    ran = {t for t, _m, _o, _s in checks}
    for kind in report.SCENE_FRAGILE_KINDS:
        assert kind in ran, f"{kind} never runs: the fragile list is stale"
        assert kind.split("·")[-1] in section, (kind, section)
    assert "whole" in section and report.REPORT_NAME in section


def test_end_phrase_measures_ties():
    """**Review m1.** `_end_phrase` printed "the set's largest" when `d >= largest`: a tie looked like a strict
    maximum. The measured real report has **seven cells** equal to the pool's largest excess. The phrase now reads
    the number of cells equal to the end."""
    one = {"median_excess": 0.3, "max_excess": 0.5, "min_excess": 0.1,
           "max_excess_cells": 1, "min_excess_cells": 1}
    many = dict(one, max_excess_cells=7)
    assert report._end_phrase(0.5, one) == "the set's largest"
    assert "equal" in report._end_phrase(0.5, many) and "7" in report._end_phrase(0.5, many)
    assert report._end_phrase(0.4, one) == "above the median"
    assert report._end_phrase(0.2, one) == "below the median"
    assert report._end_phrase(0.1, dict(one, min_excess_cells=3)) == "equal to the set's smallest (3 cells)"


def test_scene_pool_and_percentiles_defined(ready):
    """The pool numbers are printed **with their definition**: the wave cells add up to the pool, the median's
    definition is written and the percentile's definition (linear interpolation) and the neighbouring order
    statistics are printed — otherwise the reader cannot place 0.444 from any line of the report."""
    setup, records = ready
    text = report.write(setup)
    pool_block = _block(text, "SCENE", f"{report.story.SUBCATEGORY} pool")
    rows = _scene_table(pool_block, ["wave", "cells", "options", "stores", "min", "excess", "median", "excess",
                                     "max", "excess", "median", "excess", "expected", "units"])
    assert len(rows) == len(records["scene"]["location"]["waves"]), pool_block
    pool_line = [x for x in pool_block.splitlines() if x.strip().startswith("pool ")][0]
    cells = int(pool_line.split()[1].replace(",", ""))
    assert sum(int(r[1]) for r in rows) == cells, (rows, cells)
    assert "the mean of the two middle values" in pool_block
    place = _block(text, "SCENE", "the scene's place in the pool")
    assert "linear interpolation" in place
    assert "lower neighbour" in place and "weight" in place and "rank" in place
    for q in report.story.PERCENTILES:
        assert f"\n  {q}  " in place or f"\n  {q} " in place, (q, place)
    # **Review m2.** The 630-value array is NOT printed in the report; what is printed is the place. The row can be
    # built from the neighbours, the issue is the wording: "the sorted array of the printed values" referred to
    # something that does not exist.
    assert "the sorted array of the printed `excess` values" not in place, place[:400]
    assert "at their printed place" in place, place[:400]


def test_scene_says_whether_the_day_weight_makes_a_difference_in_this_cell(ready):
    """**Review m7.** The section stresses "**day-weighted**" against "**plain**" in bold; if in this measurement
    the in-stock days of all seven weeks are equal the two rules run the same arithmetic. The report must
    **measure** which applies and say it (in the fixture the days are not equal: the distinction is real there)."""
    setup, records = ready
    text = report.write(setup)
    block = _block(text, "SCENE", "the scene's phase 2 weeks")
    days = {report.rnd(h["days"], 0) for h in records["scene"]["weeks"]}
    if len(days) == 1:
        assert "the same arithmetic" in block, block[:900]
    else:
        assert "in-stock days are not equal" in block, block[:900]


def test_scene_prose_claims_no_quantity(ready):
    """SCENE's **printed** sentences must hold no quantity the code does not compute (the ban of the legend
    block applies here with the same stems): a qualifier like "most cells", "all of them", "one of them" is a
    claim about an unmeasured distribution. The qualifiers in place (`the set's largest`, `above the median`) come
    **from the code**: they are computed against the printed median and ends."""
    setup, _ = ready
    text = report.write(setup)
    section = text.split("=== SCENE ===")[1].split("\n=== ")[0]
    for line in section.splitlines():
        m = QUANTITY.search(line)
        assert not m, (m.group(0), line)
    # The measured qualifier must be printed, otherwise the test only rewards silence
    assert "The measured place:" in section
    assert ("the set's largest" in section or "above the median" in section
            or "below the median" in section or "the set's smallest" in section), section


def test_scene_record_freshness_checked(setup):
    """An old scene record or one written at another scale is rejected (an old scene must not enter the story
    article); if there is no record at all the report is **not written**."""
    fr.write(Path(setup.output), analysis_code=analysis.code_digest())
    (Path(setup.output) / report.story.SCENE_NAME).unlink()
    with pytest.raises(report.Missing) as error:
        report.write(setup)
    assert report.story.SCENE_NAME in str(error.value)
    assert not (Path(setup.output) / report.REPORT_NAME).exists()


def test_path_median_prints_the_five_paths(ready):
    """**Round 5, reader item 2.** The heading said "from the printed path values" but only path 0 and the median
    were printed: four of the five inputs were not in the report, i.e. the claimed origin was not there. For every
    measure the five paths' values must be printed too."""
    setup, _ = ready
    text = report.write(setup)
    for _field, label, _distance in report.BEST_CRITERIA:
        block = _block(text, "ACCURACY", f"path median — {label}")
        headings = [x for x in block.splitlines() if x.strip().startswith("season")][0]
        for path in constants.PATHS:
            assert f"path {path}" in headings, (label, headings)
        assert "median" in headings
        # The E1 row's five path values + the median: six numbers
        numbers = _row_numbers(block, "AW24")
        assert len(numbers) >= len(constants.PATHS) + 1, (label, numbers)


def test_gaps_from_the_printed_values(ready):
    """The controller's rule: every gap row can be recomputed by hand from two numbers printed **in the same
    report**. Here the headline (E3 − E1) is built from the report's own contribution rows."""
    setup, _ = ready
    text = get_text(setup)
    contribution = _block(text, "MONEY", "`opt` contribution (TRY m) — both seasons")
    e1, e3 = _row_numbers(contribution, "E1"), _row_numbers(contribution, "E3")
    # E1's and E3's printed path contributions + the path median
    assert len(e1) == len(e3) == len(constants.PATHS) + 1
    gap_block = _block(text, "MONEY", "gap to E1 (TRY m) — both seasons")
    printed = _row_numbers(gap_block, "E3")      # the "E3 − E1" row: E3 is the first column
    by_hand = [report.diff(a, b, 2) for a, b in zip(e1[:-1], e3[:-1])]
    assert printed[:len(by_hand)] == pytest.approx(by_hand, abs=1e-9), (e1, e3, printed)
    # headline = the median of the printed gaps (it can be built by hand from the report's own line)
    assert _headline_gap(text) == pytest.approx(report.median(by_hand, 2), abs=1e-9)


def test_diff_from_the_printed_values():
    """`diff` **first rounds** the two values to their printed place, **then subtracts**: so every gap row can be
    recomputed by hand from two numbers printed in the report. An implementation subtracting the raw values and
    rounding afterwards prints numbers the reader cannot get (the gap shifts by 0.01)."""
    assert report.diff(1.004, 2.006, 2) == 1.01            # 2.01 − 1.00; the raw gap 1.002 would give 1.00
    assert report.diff(0.4, 0.4, 0) == 0.0
    assert report.diff(2.5, 1.4, 1) == -1.1
    a, b = 0.0049, 0.0051                                  # printed as 0.00 and 0.01
    assert report.diff(a, b, 2) == 0.01 and report.rnd(b - a, 2) == 0.0
    # ratio band: the rounding window of a ratio built from the printed numerator and denominator
    assert report.ratio_holds(1.2023, 0.7357, 0.6120)
    assert not report.ratio_holds(1.3000, 0.7357, 0.6120)
    assert report.ratio_band(0.7357, 0.6120) < 0.01         # the band is not loose


def test_best_arm_read_from_the_table(ready):
    """The "best arm per measure" line must show the smallest of that column of the report's **own table** (every
    measure is "smaller is better"). It is rebuilt from the table text."""
    setup, _ = ready
    text = get_text(setup)
    table = _block(text, "ACCURACY", "arm × measure — AW24")
    wape = {arm: _row_numbers(table, arm)[0] for arm in ("E0", "E1", "E2a", "E2b")}
    best = _block(text, "ACCURACY", "best arm per measure — AW24")
    line = [x for x in best.splitlines() if x.strip().startswith("WAPE")][0]
    assert line.split()[-2] == min(wape, key=lambda k: wape[k]), (line, wape)
    assert _number(line.split()[-1]) == pytest.approx(min(wape.values()), abs=1e-9)
    # the bias is good when near 1: the smallest bias (the under-forecasting E0) must not be chosen
    bias = {arm: _row_numbers(table, arm)[3] for arm in ("E0", "E1", "E2a", "E2b")}
    bias_line = [x for x in best.splitlines() if x.strip().startswith("phase 2")][0]
    assert bias_line.split()[-2] == min(bias, key=lambda k: abs(bias[k] - 1)), bias_line
    assert bias_line.split()[-2] != min(bias, key=lambda k: bias[k]), "the smallest bias was chosen"


def _number(text: str) -> float:
    return float(text.replace("−", "-").replace(",", ""))


def _block(text: str, section: str, subheading: str) -> str:
    """The section's block opening with `--- subheading …` (up to the next subheading)."""
    body = text.split(f"=== {section} ===")[1].split("\n=== ")[0]
    part = body.split(f"--- {subheading}")[1]
    return part.split("\n---")[0]


def _row_numbers(block: str, first_column: str) -> list[float]:
    for line in block.splitlines():
        p = line.split()
        if p and p[0] == first_column:
            return [_number(x) for x in p[1:] if re.fullmatch(NUMBER, x)]
    raise AssertionError(f"no {first_column} row:\n{block}")


def _headline_gap(text: str) -> float:
    for line in text.splitlines():
        if line.strip().startswith("HEADLINE"):
            return _number(re.search(r"[+−][\d,]+\.\d+", line).group(0))
    raise AssertionError("no HEADLINE line")


# ---------------------------------------------------------------------------
# The rules of the reading to publish (the binding decisions of the hand-out)
# ---------------------------------------------------------------------------


def _mini_data(values: dict, field_: str = "wape") -> report.ReportData:
    """The smallest `ReportData` enough to feed `_best`: arm → value for a single (path, season)."""
    rows = [{"path": 0, "season": "AW24", "arm": arm, field_: d} for arm, d in values.items()]
    return report.ReportData(game={"accuracy": {"rows": rows}}, analysis=None, calibration=None,
                             output=Path("."))


def test_best_chooses_no_arm_on_a_tie():
    """**Round 3's measurement finding.** In AW24's WAPE E2a is 0.233908 and E2b 0.234169: **both print 0.234**.
    Sorting by the raw value builds an order that cannot be read from the printed numbers (the sentence "E2a's
    WAPE is the lowest" cannot be verified from the report's own table). So the ones equal at the printed place
    are given **together**."""
    arms = ("E0", "E1", "E2a", "E2b")
    v = _mini_data({"E0": 0.42, "E1": 0.26, "E2a": 0.233908, "E2b": 0.234169})
    equal, values = report._best(v, 0, "AW24", arms, "wape")
    assert equal == ["E2a", "E2b"], equal
    assert [report.ratio3(x) for x in values] == ["0.234", "0.234"], values
    # A single arm on diverging values
    v2 = _mini_data({"E0": 0.42, "E1": 0.26, "E2a": 0.2341, "E2b": 0.2300})
    assert report._best(v2, 0, "AW24", arms, "wape")[0] == ["E2b"]
    # The equal arms' values are equal as **printed**, not as raw values
    assert values != [0.233908, 0.234169], "raw values returned as printed values"
    # For the bias the measure is the distance from 1; an equal distance on the two sides of 1 is a tie too — and
    # then two **different** values are equally good: printing a single value would make a cell contradicting the
    # main table
    v3 = _mini_data({"E0": 1.4, "E1": 1.3, "E2a": 0.9, "E2b": 1.1}, field_="bias_phase2")
    equal3, values3 = report._best(v3, 0, "AW24", arms, "bias_phase2", True)
    assert equal3 == ["E2a", "E2b"], equal3
    assert [report.ratio3(x) for x in values3] == ["0.900", "1.100"], values3


def test_equal_arms_printed_together(ready, monkeypatch):
    """A tie enters the table and the sentence as `E2a = E2b` and that cell **does not count as agreeing**: if the
    measure does not separate two arms "the best of all four measures is the same arm" cannot be said."""
    setup, _ = ready
    original = report._best

    def equalising(v, path, season, arms, field_, distance_from_one=False):
        arm, value = original(v, path, season, arms, field_, distance_from_one)
        return (["E2a", "E2b"], [value[0], value[0]]) if field_ == "wape" else (arm, value)

    monkeypatch.setattr(report, "_best", equalising)
    text = report.write(setup)
    assert "WAPE → E2a = E2b" in text, text.split("best arm per measure — AW24")[1][:600]
    assert "the best of all four measures is the same arm" not in text
    # The VALUE column of the tied cell shows both values too (a single value would contradict the main table)
    table = _block(text, "ACCURACY", "best arm per measure — AW24")
    wape_line = [x for x in table.splitlines() if x.strip().startswith("WAPE")][0]
    assert wape_line.count("=") == 2, wape_line


def test_side_effects_separate_row(ready):
    """K6: the revenue flowing to non-test options is a **separate row** and enters nowhere in the headline. In
    the fake record the side-effect and contribution spreads are different on purpose, so if the headline read
    the side effect the number would change and this test would fail."""
    setup, records = ready
    text = get_text(setup)
    assert "SIDE EFFECTS" in text
    side = records["game"]["cost"]["total"]["side_effects"]["e3_minus_e1"]["median"]
    headline = records["game"]["cost"]["total"]["e3_minus_e1"]["median"]
    assert report.rnd(report.mtry(side), 2) != report.rnd(report.mtry(headline), 2)   # the fixture tells apart
    for line in text.splitlines():
        if line.strip().startswith("HEADLINE"):
            assert report.s(report.mtry(side), 2) not in line, line
    # the side-effect value only in the SIDE EFFECTS block
    block = text.split("--- SIDE EFFECTS")[1]
    assert report.s(report.mtry(side), 2) in block


def test_headline_reading_derived_from_the_number(setup):
    """**Round 3's measurement finding.** In the real record the E3 − E1 median is **negative** (in both seasons,
    on five paths of five): knowing the truth's curve **loses** money in this decision chain. A headline printed
    as a fixed "the cost of misreading the curve" would tell the wrong sign on this data.

    So the headline's reading is derived from the number; all three cases are tested."""
    expected = {1: "**gains**", -1: "**loses**", 0: "**cannot be told apart**"}
    for sign, word in expected.items():
        fr.write(Path(setup.output), analysis_code=analysis.code_digest(), headline_sign=sign)
        text = report.write(setup)
        line = [x for x in text.splitlines() if x.startswith("HEADLINE")]
        assert len(line) == 1, line
        assert word in line[0], (sign, line[0])
        for other, other_word in expected.items():
            if other != sign:
                assert other_word not in line[0], (sign, other)
        # The sign agrees with the printed median
        number = float(re.search(NUMBER, line[0].split(":", 1)[1]).group(0)
                       .replace("−", "-").replace(",", ""))
        assert (number > 0) is (sign > 0) and (number < 0) is (sign < 0), (sign, number)


def test_order_split_by_a_tie_has_its_own_sentence(ready, monkeypatch):
    """**Round 4.** If a cell does not count as agreeing only because of a **tie** (all four measures give the same
    tied string), the old code fell into the `else` branch and printed "… do not put them in the same order (in
    the  cell …)" with an empty season list: both a broken sentence and a **wrong** claim — the measures do put
    them in the same order, they only do not separate two arms."""
    setup, _ = ready
    original = report._best

    def all_equal(v, path, season, arms, field_, distance_from_one=False):
        _arm, value = original(v, path, season, arms, field_, distance_from_one)
        return ["E2a", "E2b"], [value[0], value[0]]

    monkeypatch.setattr(report, "_best", all_equal)
    text = report.write(setup)
    item = [x for x in text.split("=== LIMITS ===")[1].splitlines() if x.startswith("3.")][0]
    assert "do not separate two arms" in item, item
    assert "do not put them in the same order" not in item, item
    assert "(in the  cell" not in item, f"empty season list: {item}"
    assert "E2a = E2b" in item, item
    # In a cell that really diverges (a tie and a divergence together) the arm list must be built **from the
    # arms**: "the arms coming out best: E2a, E2a = E2b, E2b" would be an unreadable list

    def wape_equal(v, path, season, arms, field_, distance_from_one=False):
        arm, value = original(v, path, season, arms, field_, distance_from_one)
        return (["E2a", "E2b"], [value[0], value[0]]) if field_ == "wape" else (arm, value)

    monkeypatch.setattr(report, "_best", wape_equal)
    fr.write(Path(setup.output), analysis_code=analysis.code_digest(), measures_differ=True)
    mixed = report.write(setup)
    item2 = [x for x in mixed.split("=== LIMITS ===")[1].splitlines() if x.startswith("3.")][0]
    arm_list = item2.split("the arms coming out best in the measured cells: ")[1].split(")")[0]
    assert " = " not in arm_list, item2
    assert all(x.strip() in report.ARMS for x in arm_list.split(",")), arm_list
    # If two cells diverge, the plural: "cells"
    assert "cells the measures choose" in item2 and "SS25 (summer) cell the" not in item2, item2


def test_side_effect_zero_cell_is_dropped(setup):
    """**The edge the reviewer named.** `MONEY/side effects·apart from the headline` is an inequality claim: if a
    season's headline median and side-effect median are **both exactly 0** it cannot hold. The rule is not to
    loosen the threshold but to drop that **cell's** check — and the report says it dropped it."""
    fr.write(Path(setup.output), analysis_code=analysis.code_digest(), headline_sign=0, side_zero=True)
    text = report.write(setup)                     # must not fail
    assert "**both exactly zero**" in text, text.split("=== MONEY ===")[1][:3000]
    # Outside the dropped cell the check still runs
    assert "checks held" in text


def test_no_ordering_by_a_single_measure(ready):
    """The binding decision of the hand-out: the two pooled measures are printed **side by side** and there is no
    "winner" row (different measures put the two corrections in different orders)."""
    setup, _ = ready
    text = get_text(setup)
    table = _block(text, "ACCURACY", "arm × measure — AW24")
    # The opening paragraph names both measures; what is tested must be **the table's columns**
    heading = [x for x in table.splitlines() if x.split()[:1] == ["arm"]][0]
    assert "WAPE" in heading and "symmetric WAPE" in heading, heading
    assert heading.index("WAPE") < heading.index("symmetric WAPE")       # side by side, in this order
    for arm in ("E0", "E1", "E2a", "E2b"):
        assert len(_row_numbers(table, arm)) == len(report.MEASURE_HEADINGS), arm
    assert "winner" not in text.lower()
    assert "best" in text.lower()            # the best arm per measure is printed, no single order


def test_decomposition_does_not_claim_where_the_error_is(ready):
    """The reading Task 6 withdrew cannot come back: `decompose` gives **the truth's make-up**, not where an arm's
    error is. That sentence reappearing in the report is a flaw."""
    setup, _ = ready
    text = get_text(setup).lower()
    for forbidden in ("error is in the life", "the whole error", "error component", "the error's component"):
        assert forbidden not in text, forbidden
    assert "what the truth's trend is made of" in text or "the truth's make-up" in text


def test_calibration_does_not_say_found(ready):
    """The α table is flat (the gap between the best and the second is in the ‰ range): the report may print the
    table but cannot say the calibration "found" α; it **measures** the gap and prints it."""
    setup, _ = ready
    text = get_text(setup)
    for m in re.finditer(r"\bfound\b", text):
        assert text[max(0, m.start() - 4):m.start()] == "not ", text[max(0, m.start() - 80):m.end() + 20]
    control = text.split("=== CONTROL ===")[1].split("===")[0]
    assert "flat" in control and "second" in control


# ---------------------------------------------------------------------------
# Missing and old input
# ---------------------------------------------------------------------------


def test_missing_input_writes_no_report(setup):
    """If an input is missing no report is **written** in the strict mode (exit 1); `--draft` skips the section and
    exits 2 (that output cannot be a source for the articles)."""
    fr.write(Path(setup.output), analysis_code=analysis.code_digest())
    (Path(setup.output) / "analysis.json").unlink()
    with pytest.raises(report.Missing) as error:
        report.write(setup)
    assert "analysis.json" in str(error.value)
    assert not (Path(setup.output) / report.REPORT_NAME).exists()
    text = report.write(setup, draft=True)
    assert "DRAFT" in text and "[missing:" in text
    # The draft writes to **its own** file; the path the number check reads stays empty
    assert not (Path(setup.output) / report.REPORT_NAME).exists(), "the draft wrote report.txt"
    draft_file = Path(setup.output) / report.DRAFT_NAME
    assert draft_file.is_file() and draft_file.read_text(encoding="utf-8") == text


def test_main_exit_codes(setup, monkeypatch, capsys):
    """CLI: a clean report 0, a draft 2, a missing input 1, a broken check 1. `environment_module.setup` is
    patched: the real `output/` (the folder the grid writes) is **neither read nor written** in a test."""
    monkeypatch.setattr(report.environment_module, "setup", lambda *a, **k: setup)
    assert report.main([]) == 1                                  # no game.json
    assert "Missing" in capsys.readouterr().err
    fr.write(Path(setup.output), analysis_code=analysis.code_digest())
    assert report.main([]) == 0
    assert report.main(["--draft"]) == 2
    fr.write(Path(setup.output), broken="money_contribution", analysis_code=analysis.code_digest())
    capsys.readouterr()
    assert report.main([]) == 1
    assert "conservation broken" in capsys.readouterr().err


def test_old_analysis_rejected(setup):
    """If `analysis.json` was not written with today's `analysis.py` the report does not accept it (old discovery
    numbers must not enter an article)."""
    fr.write(Path(setup.output), analysis_code="oldcode")
    with pytest.raises(report.Missing) as error:
        report.write(setup)
    assert "analysis.json" in str(error.value)


def test_missing_run_rejected(setup):
    """If the grid is half done (a run is not in the record) the report fails: a half grid's headline cannot be
    published."""
    records = fr.write(Path(setup.output), analysis_code=analysis.code_digest())
    o = records["game"]
    name = game.run_name(3, constants.CONSUMER, "SS25", "E2b")
    del o["runs"][name]
    (Path(setup.output) / "game.json").write_text(json.dumps(o, ensure_ascii=False), encoding="utf-8")
    with pytest.raises((report.Missing, AssertionError)) as error:
        report.write(setup)
    assert name in str(error.value)


# ---------------------------------------------------------------------------
# The run-free analysis
# ---------------------------------------------------------------------------


def toy_records():
    import pandas as pd
    return pd.DataFrame({
        "cell": [1, 1, 2, 2, 3], "store_id": ["s1", "s1", "s1", "s1", "s2"],
        "product_id": ["p1", "p1", "p2", "p2", "p1"], "week": [0, 1, 0, 1, 0],
        "A": [10.0, 8.0, 4.0, 2.0, 6.0], "N": [7.0, 7.0, 5.0, 7.0, 3.0],
        "wave": [1, 1, 2, 2, 1], "subcategory": ["Jumper", "Jumper", "Skirt", "Skirt", "Jumper"],
        "category": ["Top", "Top", "Bottom", "Bottom", "Top"]})


def test_analysis_record_measures():
    """Record counts: rows, cells, the subcategory breakdown; the breakdown sums to the whole."""
    o = analysis.measure_records(toy_records())
    assert o["rows"] == 5 and o["cells"] == 3 and o["subcategories"] == 2
    assert o["in_stock_days"] == 29.0 and o["adjusted_sales"] == 30.0
    assert sum(a["rows"] for a in o["sub"].values()) == o["rows"]
    assert sum(a["in_stock_days"] for a in o["sub"].values()) == o["in_stock_days"]
    assert o["sub"]["Jumper"]["rows"] == 3 and o["max_week"] == 1


def test_analysis_exposure_measures():
    """Exposure counts: the bin rows sum to the whole, the unmeasurable rows are counted apart."""
    m = toy_records().assign(exposure=[0.0, 0.1, 0.4, float("nan"), 0.2],
                             siblings=[3, 3, 0, 5, 4], continuity_siblings=[1, 1, 0, 2, 1])
    o = analysis.measure_exposure(m)
    assert o["rows"] == 5 and o["unmeasurable"] == 1
    assert o["unmeasurable_share"] == pytest.approx(0.2)
    assert sum(o["bin_rows"].values()) == o["rows"]
    assert o["bin_rows"]["-1"] == o["unmeasurable"]
    assert o["rows_without_siblings"] == 1 and o["continuity_mean"] <= o["siblings_mean"]
    assert o["p10"] <= o["p50"] <= o["p90"]
    assert list(o["bin_edges"]) == sorted(o["bin_edges"])


def test_analysis_record_shape(tmp_path):
    """The `write` output carries the keys the report expects and `code` is the digest of today's code."""
    record = {"version": analysis.VERSION, "scale": "full", "code": analysis.code_digest(), "path": 0,
              "source": "published", "seasons": {}}
    assert set(record) == set(fr.analysis_record())
    assert len(analysis.code_digest()) == 16 and analysis.code_digest() == analysis.code_digest()
    # the digest carries **all** four files: if one drops out the digest must change (the report rejects an old
    # analysis)
    assert len(analysis.CODE_FILES) == 4
    for d in analysis.CODE_FILES:
        missing = tuple(x for x in analysis.CODE_FILES if x != d)
        assert analysis.code_digest(missing) != analysis.code_digest(), d


@pytest.mark.data
def test_analysis_from_the_published_data(tmp_path):
    """The discovery numbers on the real v4 connection (not run while the grid runs: `-m data` deselected)."""
    o = md_game.Setup(scale="full", cache=tmp_path / "r", output=tmp_path / "o", learning=tmp_path / "l")
    record = analysis.write(seasons=("AW24",), setup=o)
    assert record["seasons"]["AW24"]["records"]["rows"] > 0
    assert (Path(o.output) / "analysis.json").is_file()


# ---------------------------------------------------------------------------
# The fixture's faithfulness to the real record
# ---------------------------------------------------------------------------

REAL_RECORD = Path(__file__).resolve().parents[1] / "output" / "game.json"


def test_lumoda_record_is_season_keyed():
    """**Round 3's root finding.** The real Lumoda run's `metrics` are **season keyed** (`{"AW24": {...},
    "SS25": {...}}`), the arm runs' are flat; path 0's carries the two calibration seasons too, because that run
    covers them as well. `option_table` is a season → file dict too. Lumoda carries **no** contract
    (`conservation`) and no `side_effects`: it is the base run.

    The fixture built all of these flat and so 272 tests had passed on a record unlike the real one — exactly the
    flaw the first review warned of for the fake report."""
    o = fr.game_record()
    for path in constants.PATHS:
        r = o["runs"][game.run_name(int(path), md_game.LUMODA)]
        expected = set(constants.TEST_SEASONS) | (fr.CALIBRATION_SEASONS if int(path) == 0 else set())
        assert set(r["metrics"]) == expected, (path, list(r["metrics"]))
        for season, block in r["metrics"].items():
            assert "total_revenue" in block and "contribution" in block, (path, season)
        assert set(r["option_table"]) == expected
        assert "conservation" not in r and r.get("conservation") is None
        assert "side_effects" not in r
        assert r["lumoda_key"] == r["key"]
    # The arm runs must stay flat
    flat = o["runs"][game.run_name(0, constants.CONSUMER, "AW24", "E1")]
    assert "total_revenue" in flat["metrics"] and isinstance(flat["option_table"], str)
    # `totals` is FLAT in every arm (the two seasons' option tables are joined and measured again)
    for arm in (md_game.LUMODA, constants.CONTROL, *constants.MONEY_ARMS):
        assert "total_revenue" in o["totals"]["0"][arm]["metrics"], arm


def test_contribution_mtry_reads_lumodas_season(ready):
    """**Round 4, a live trap.** `contribution_mtry`'s Lumoda branch read `r["metrics"]["contribution"]`; in the
    real record that dict is **season keyed**, i.e. called it would raise `KeyError`. The branch is not dead: the
    Lumoda season contribution table can use it and it must give the right answer."""
    setup, records = ready
    v = report.prepare(setup, analysis_code=analysis.code_digest())
    for path in constants.PATHS:
        blocks = records["game"]["runs"][game.run_name(int(path), md_game.LUMODA)]["metrics"]
        for season in constants.TEST_SEASONS:
            assert report.contribution_mtry(v, path, season, md_game.LUMODA) == pytest.approx(
                report.mtry(blocks[season]["contribution"]))
    # A season Lumoda does not carry gives a readable error
    with pytest.raises(report.Missing):
        report.contribution_mtry(v, 1, "AW23", md_game.LUMODA)


def test_lumoda_season_contributions_sum_to_the_totals():
    """In the measured record the contribution sum of Lumoda's **test seasons** equals `totals`' contribution one
    to one (measured: gap 0.0 on five paths). The calibration seasons do **not** enter the sum."""
    o = fr.game_record()
    for path in constants.PATHS:
        r = o["runs"][game.run_name(int(path), md_game.LUMODA)]["metrics"]
        per_season = sum(r[s]["contribution"] for s in constants.TEST_SEASONS)
        assert per_season == pytest.approx(o["totals"][str(int(path))][md_game.LUMODA]["metrics"]["contribution"])


@pytest.mark.skipif(not REAL_RECORD.is_file(),
                    reason="no output/game.json (`output/` is in .gitignore): that the fixture has the MEASURED "
                           "record's shape was NOT CHECKED; test_lumoda_record_is_season_keyed, which pins the "
                           "shape in code, runs instead")
def test_fake_record_has_the_real_shape():
    """The fixture must have the **measured** record's shape: key sets and types. This test reads the real
    `output/game.json` only for its **shape** (it looks at no number), because where the fixture does not resemble
    the real record none of the 124 checks says anything."""
    real = json.loads(REAL_RECORD.read_text(encoding="utf-8"))
    fake = fr.game_record()
    assert set(fake) <= set(real) | {"summary_error"}, set(fake) - set(real)
    for name in ("scale", "runs", "paths", "totals", "accuracy", "cost", "curve_overlap"):
        assert name in fake, name
    samples = [game.run_name(0, md_game.LUMODA), game.run_name(1, md_game.LUMODA),
               game.run_name(0, constants.CONSUMER, "AW24", "E1"),
               game.run_name(0, constants.CONTROL, "AW24")]
    for run in samples:
        g, s_ = real["runs"][run], fake["runs"][run]
        missing = {a for a in g if a not in s_} - {"quartiles", "accuracy", "demand_seed", "engine_seconds",
                                                    "run_seconds", "peak_memory_gb", "measure_seconds"}
        assert not missing, (run, sorted(missing))
        assert set(s_["metrics"]) == set(g["metrics"]), (run, "metrics shape")
        assert type(s_["option_table"]) is type(g["option_table"]), (run, "option_table")
        for a in ("conservation", "side_effects", "curve"):
            assert (a in s_ and s_[a] is not None) == (a in g and g[a] is not None), (run, a)
    assert set(fake["totals"]["0"]) == set(real["totals"]["0"])
    assert set(fake["totals"]["0"][md_game.LUMODA]["metrics"]) == set(
        real["totals"]["0"][md_game.LUMODA]["metrics"])
    assert set(fake["cost"]) == set(real["cost"])
    assert set(fake["cost"]["total"]) == set(real["cost"]["total"])
    assert set(fake["accuracy"]) == set(real["accuracy"])
    assert set(fake["accuracy"]["rows"][0]) == set(real["accuracy"]["rows"][0])
    assert set(fake["accuracy"]["detail"]["0_AW24"]) == set(real["accuracy"]["detail"]["0_AW24"])


REAL_REPORT = Path(__file__).resolve().parents[1] / "output" / "report.txt"
REAL_ANALYSIS = Path(__file__).resolve().parents[1] / "output" / "analysis.json"
REAL_CALIBRATION = Path(__file__).resolve().parents[1] / "output" / "calibration.json"
REAL_SCENE = Path(__file__).resolve().parents[1] / "output" / report.story.SCENE_NAME
# The headline numbers to publish (from the measured record; the articles will quote them). The measurement is
# **not pinned**: when the grid is legitimately run again a test turning red invites exactly the carelessness it
# wants to prevent, since the easiest way back to green is fixing three strings. What protects the headline: the
# number check looks for every number of an article in `output/report.txt` (and names a missing one) and the
# report's HEADLINE sentence derives from the sign (M53).


@pytest.mark.skipif(not (REAL_RECORD.is_file() and REAL_ANALYSIS.is_file()
                         and REAL_CALIBRATION.is_file() and REAL_SCENE.is_file()),
                    reason="no output/game.json, analysis.json or scene.json (`output/` is in .gitignore): that the "
                           "report prints with the REAL record and prints the headline medians was NOT CHECKED; "
                           "the conservation floors are tested on the fake record only")
def test_real_report_checks_hold(tmp_path):
    """**The grid is done: the report really prints with the measured record.** The inputs are copied to
    `tmp_path` (the test must not overwrite the real `output/report.txt`) and the report is produced there: every
    check must hold, the floor must be met and the headline numbers to publish must come out as in the record."""
    output = tmp_path / "output"
    output.mkdir()
    for name in ("game.json", "analysis.json", "calibration.json", report.story.SCENE_NAME):
        shutil.copy2(REAL_RECORD.parent / name, output / name)
    setup = md_game.Setup(scale="full", cache=tmp_path / "r", output=output, learning=tmp_path / "l")
    text = report.write(setup)
    assert (output / report.REPORT_NAME).is_file()
    m = CHECK_LINE.search(text)
    assert m, "no conservation count printed"
    _held, kinds, instances = (_whole(x) for x in m.groups())
    assert kinds >= report.CHECK_KIND_FLOOR and instances >= report.CHECK_FLOOR, (kinds, instances)
    # The kind count is a property of the **code**: not a measurement, so it is pinned as an exact number
    assert kinds == report.CHECK_KIND_COUNT, (kinds, report.CHECK_KIND_COUNT)
    # The headline's three medians are printed as computed from the record (the number is not pinned, the
    # **derivation** is tested)
    record = json.loads(REAL_RECORD.read_text(encoding="utf-8"))
    for season in ("AW24", "SS25", "total"):
        raw = report.rnd(report.mtry(record["cost"][season]["e3_minus_e1"]["median"]), 2)
        assert report.signed(raw, 2) in text, (season, raw)
    # The measured headline is NEGATIVE: the reading sentence must say so (the finding itself)
    headline = [x for x in text.splitlines() if x.startswith("HEADLINE")][0]
    assert "**loses**" in headline, headline
    # The decomposition rows must be built from the printed cells on the REAL record too: on the fake record the
    # `non-life multiplier` prints the same as the raw value and the check there does not tell that mutation apart
    check_decomposition_products(text)


@pytest.mark.skipif(not REAL_REPORT.is_file(),
                    reason="no output/report.txt (`output/` is in .gitignore): that the kind floor comes from the "
                           "MEASURED report was NOT CHECKED; the kind count is still tested on every run in exact "
                           "equality with CHECK_KIND_COUNT")
def test_check_floor_from_the_real_count():
    """The floor must come from the **measured** number, not an estimate: it must be close to the kind count the
    real report prints, with a margin of at most two kinds. Why the margin is small: the only kind that can
    legitimately vanish on a correct record is `MONEY/side effects·apart from the headline` (it drops if both
    medians are exactly zero in all its cells)."""
    m = CHECK_LINE.search(REAL_REPORT.read_text(encoding="utf-8"))
    assert m, "no conservation count in the real report"
    _held, kinds, instances = (_whole(x) for x in m.groups())
    assert kinds == report.CHECK_KIND_COUNT, (kinds, report.CHECK_KIND_COUNT)
    assert report.CHECK_KIND_FLOOR == report.CHECK_KIND_COUNT - 1
    assert report.CHECK_FLOOR <= instances, (report.CHECK_FLOOR, instances)
    assert (instances - report.CHECK_FLOOR) / instances <= 0.10, "the instance floor is far below the measured"


def test_side_effect_gaps_from_the_printed_values(ready):
    """**Round 5, my own sweep.** The SIDE EFFECTS block printed only the **gaps**; their operands (the arms' own
    non-test revenue gaps) were nowhere in the report, i.e. "−0.12" was a number the reader could rebuild from no
    two lines. The contribution side has that table (arm × path); the side-effect side must have it too."""
    setup, _ = ready
    text = report.write(setup)
    raw = _block(text, "MONEY", "SIDE EFFECTS · the arms' non-test revenue gap")
    gaps = _block(text, "MONEY", "SIDE EFFECTS · gap to E1")
    e1 = _row_numbers(raw, "E1")
    for arm in ("E2a", "E2b", "E3"):
        arms_ = _row_numbers(raw, arm)
        gap_row = _row_numbers(gaps, arm)
        by_hand = [report.diff(a, b, 2) for a, b in zip(e1[:len(constants.PATHS)],
                                                        arms_[:len(constants.PATHS)])]
        assert gap_row[:len(by_hand)] == pytest.approx(by_hand, abs=1e-9), (arm, by_hand, gap_row)


def test_season_total_prints_its_band(ready):
    """**Round 5, my own sweep.** The "the two seasons' total from the printed season contributions" table prints
    the `total` and `sum of the printed` columns side by side and in the measured record they diverge by 0.01 on
    five rows — without its band printed the reader reads the report as contradicting itself."""
    setup, _ = ready
    text = report.write(setup)
    block = _block(text, "MONEY", "the two seasons' total from the printed season contributions")
    assert report.s(report.band(len(constants.TEST_SEASONS)), 3) in block, block[:700]


def test_across_arm_equality_claim_names_its_source(ready):
    """**Round 5, my own sweep.** The heading "the truth's phase ÷ window ratio does not depend on the arm" is a
    claim about every arm, but the table prints only the shared value: the arms' own actual ratios are not in the
    report. It must say the claim is tested by a **check**, otherwise the reader can verify it from no line of
    the report."""
    setup, _ = ready
    text = report.write(setup)
    block = _block(text, "ACCURACY", "the truth's phase ÷ window ratio does not depend on the arm")
    assert "check" in block.lower(), block[:600]
