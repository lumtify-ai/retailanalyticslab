"""report.py: English format, one rounding, buffer + conservation (stdout empty and exit 1 when broken), missing or
old inputs, the section order (spec §5), the headline questions (spec §4.6), no year printed, conditional claims. No
real data (`tests/fake_report`); the end-to-end run by hand (`report.py > output/report.txt`).

Ported from the Turkish `tests/test_rapor.py`: the same checks, English labels and number format. The parity
test (`test_fake_report_equals_turkish_line_by_line`, marker `parity`) compares this report with the Turkish one
rendered from the Turkish fake inputs (`tests/parity/tr_fake_report.py`), line by line."""

import copy
import re

import pytest

import fake_report
import report
import scenarios


def _text(tmp_path, g=None, **extra) -> str:
    v = report.prepare(**fake_report.write(tmp_path, g), **extra)
    code, text = report.buffered(lambda: report.body(v))
    assert code == 0, text
    return text


def _section(text: str, name: str) -> str:
    start = text.index(f"=== {name} ===")
    end = text.find("\n=== ", start + 1)
    return text[start:] if end < 0 else text[start:end]


# --------------------------------------------------------------------------- format and rounding


def test_english_format():
    assert report.s(1234567.891, 2) == "1,234,567.89" and report.s(824165) == "824,165"
    assert report.s(-3.2, 1) == "−3.2" and report.s(-0.0004, 3) == "0.000" and report.s(None) == "—"
    assert report.pct(68.97698) == "68.98%" and report.pct_of(0.1234) == "12.3%" and report.pct(-4.56, 1) == "−4.6%"
    assert report.signed(1.234, 2) == "+1.23" and report.signed(-0.001, 2) == "0.00"
    assert report.gap_text("t", 37_490_000, 38_020_000) == "+0.53 TRY m (+0.5)"
    assert report.gap_text("y", 46.57, 40.73) == "−5.84 pts (−5.8)" and report.gap_text("a", 4252.0, 2229.0) == "−2,023"
    assert report.wk(0) == "0" and report.wk(-8) == "−8" and report.wk(3) == "+3"
    assert report.week_text(-8) == "8 weeks before the markdown" and report.week_text(0) == "the markdown week"
    assert report.week_text(-1) == "1 week before the markdown"
    assert report.day_text(2) == "2 days after the markdown day (day 3 of the markdown)"


def test_one_rounding():
    """A one-decimal gap is the two-decimal gap rounded once, not the gap of the one-decimal levels; the demo and the
    report round by the same rule."""
    for x2, x1 in ((0.95, 1.0), (-0.35, -0.4), (0.25, 0.3), (1.45, 1.5), (0.02, 0.0)):
        assert report.one_decimal(x2) == pytest.approx(x1)
    a, c = 40.04, 40.15                                   # two decimals: +0.11 → +0.1; one-decimal levels 40.0 / 40.2
    assert report.diff(a, c, 2) == pytest.approx(0.11) and report.diff1(a, c) == pytest.approx(0.1)
    assert report.diff(a, c, 1) == pytest.approx(0.2)
    assert report.gap_text("y", a, c) == "+0.11 pts (+0.1)"
    for x in (10.045, 94.2449, 37.205, 0.65, 4.2449):
        assert scenarios.round1(x) == report.one_decimal(report.rnd(x, 2))
    assert scenarios.round1(10.045) == pytest.approx(10.1)          # one decimal directly would give 10.0
    for a, c in ((37.4949, 38.0251), (21.814, 21.8149), (15.68, 15.6849), (-1.005, 2.004)):
        assert scenarios.diff1(a, c) == report.diff1(a, c)


def test_report_gaps_from_the_printed_values(tmp_path):
    """PATH 0's gap line prints the two-decimal gap and its one-decimal value rounded once."""
    m = _section(_text(tmp_path), "PATH 0")
    found = re.findall(r"([+−]?\d+\.\d\d) (?:TRY m|pts) \(([+−]?\d+\.\d)\)", m)
    assert len(found) > 50
    for two, one in found:
        x2 = float(two.replace("−", "-"))
        assert report.s(report.one_decimal(x2), 1) == one.lstrip("+")
    assert "opt: season contribution +0.53 TRY m (+0.5)" in m


# --------------------------------------------------------------------------- buffer, conservation, missing


def test_report_full_and_section_order(tmp_path):
    m = _text(tmp_path)
    order = [m.index(f"=== {name} ===") for name, _ in report.SECTIONS]
    assert order == sorted(order) and [name for name, _ in report.SECTIONS] == [
        "DATA", "ELASTICITY", "CALIBRATION", "PATH 0", "DECOMPOSITION", "QUARTILES", "PATHS", "FORECAST ACCURACY",
        "SIDE EFFECTS", "STORY", "DEMO", "NARRATIVE ASSUMPTIONS", "CONSERVATION"]
    where = {1: "PATH 0", 2: "DECOMPOSITION", 3: "PATH 0", 4: "ELASTICITY", 5: "DECOMPOSITION", 6: "PATH 0",
             7: "QUARTILES", 8: "STORY"}
    for n, section in where.items():
        assert m.count(f"QUESTION {n} · ") == 1 and f"QUESTION {n} · " in _section(m, section)
        line = next(s for s in m.splitlines() if s.startswith(f"QUESTION {n} · "))
        assert "\n" not in line and len(line) > 40
    assert "checks held" in _section(m, "CONSERVATION") and "DRAFT" not in m
    assert "cast:" in _section(m, "NARRATIVE ASSUMPTIONS")


def test_report_no_date(tmp_path):
    """The report prints no year apart from season codes in the lines that go into the articles (the whole output);
    the inputs have ISO dates."""
    g = fake_report.inputs()
    assert "2025-06-30" in str(g["story"]) and "2023-01-01" in str(g["analysis"])
    m = _text(tmp_path, g)
    assert report.years(m) == [] and "SS25" in m and "AW24" in m
    assert report.years("week 2025 and 1999; a2019b; SS25; 12.024; 20261021") == ["2025", "1999"]


@pytest.mark.parametrize("brk", [
    lambda g: g["game"]["runs"]["opt_SS25"]["conservation"].__setitem__("rpt_identical", False),
    lambda g: g["game"]["runs"]["p2_rule_AW24"].__setitem__("valid", False),
    lambda g: g["game"]["runs"]["cal_uniform_50_SS24"]["conservation"].__setitem__("calendar_floor", False),
    lambda g: g["game"]["runs"]["rule_AW24"]["metrics"].__setitem__("supply_units", 48_001.0),
    lambda g: g["game"]["totals"]["3"]["opt"].__setitem__("valid", False),
    lambda g: g["game"]["paths"]["0"].__setitem__("source", "case:lumoda_x"),
    lambda g: g["analysis"]["seasons"]["SS25"]["funnel"].__setitem__("supply", 60_001.0),
    lambda g: g["analysis"]["seasons"]["AW24"]["steps"]["distribution"].__setitem__("0.40", 1),
    lambda g: g["story"]["elasticity"]["checks"]["opt"].__setitem__("equal", False),
    lambda g: g["story"].__setitem__("lumoda_key", "other"),
    lambda g: g["story"].__setitem__("missing_arms", ["oracle_SS25"]),
    lambda g: g["calibration"]["rule"].__setitem__("alpha", 1.5),
    lambda g: g["analysis"]["seasons"]["SS25"]["metrics"]["metrics"].__setitem__("markdown_try", 1.0),
    lambda g: g["analysis"]["seasons"]["AW23"]["metrics"]["quartiles"][3].__setitem__("markdown_try", 1.0),
    lambda g: g["analysis"]["seasons"]["AW24"]["funnel"].__setitem__("dead_stock", 1.0),
    lambda g: g["game"]["runs"]["rule_no_dc_SS25"]["conservation"].__setitem__("window", False),
    lambda g: g["game"]["runs"]["rule_calendar_AW24"]["parameters"].__setitem__("alpha", 2.0),
    lambda g: g["story"]["jumpsuits"]["few"].__setitem__("dead_stock", 1.0),
    lambda g: g["analysis"]["seasons"]["SS25"]["funnel"].__setitem__(
        "left_store", g["game"]["runs"]["lumoda"]["metrics"]["SS25"]["exit_left_store_units"] + 451),
    lambda g: g["analysis"]["seasons"]["SS25"]["funnel"].__setitem__(
        "left_store", g["game"]["runs"]["lumoda"]["metrics"]["SS25"]["exit_left_store_units"] - 1),
    lambda g: g["story"]["jumpsuits"]["many"]["exit_left"].__setitem__("store", 0.0),
    lambda g: g["game"]["totals"]["0"]["rule_no_dc"].__setitem__("valid", False),
], ids=["rpt_identical", "invalid_path2", "calibration_floor", "same_goods_supply", "total_invalid", "path0_published",
        "data_supply", "data_steps", "decision_moment", "story_lumoda", "story_missing_arm", "calibration_choice",
        "data_markdown_metrics", "data_quartile_metrics", "data_dead_stock", "ablation_conservation", "ablation_alpha",
        "story_dead_stock", "ghost_upper", "ghost_lower", "story_ghost_lower", "ablation_total"])
def test_report_empty_when_conservation_breaks(tmp_path, capsys, brk):
    g = fake_report.inputs()
    brk(g)
    v = report.prepare(**fake_report.write(tmp_path, g))
    assert report.buffered(lambda: report.body(v)) == (1, "")
    caught = capsys.readouterr()
    assert caught.out == "" and "conservation broken" in caught.err


def test_report_main_missing_run_empty_and_exit_1(tmp_path, capsys, monkeypatch):
    """With a grid run missing the strict mode raises `Missing`: stdout empty, exit 1; a draft skips the section and
    lists the missing inputs (exit 2)."""
    g = fake_report.inputs()
    del g["game"]["runs"]["p3_opt_SS25"]
    k = fake_report.write(tmp_path, g)
    with pytest.raises(report.Missing, match="p3_opt_SS25"):
        report.prepare(**k)
    real = report.prepare
    monkeypatch.setattr(report, "prepare", lambda small=False, draft=False: real(**k, draft=draft))
    assert report.main([]) == 1
    caught = capsys.readouterr()
    assert caught.out == "" and "p3_opt_SS25" in caught.err
    assert report.main(["--draft"]) == 2
    out = capsys.readouterr().out
    assert "[missing paths: 3]" in out and "DRAFT" in out and "=== CONSERVATION ===" in out


def test_report_main_exit_1_if_a_year_is_printed(tmp_path, capsys, monkeypatch):
    g = fake_report.inputs()
    g["story"]["jumpsuits"]["many"]["model_name"] = "Dungarees 2025"
    k = fake_report.write(tmp_path, g)
    real = report.prepare
    monkeypatch.setattr(report, "prepare", lambda small=False, draft=False: real(**k, draft=draft))
    assert report.main([]) == 1
    caught = capsys.readouterr()
    assert caught.out == "" and "prints a year (2025)" in caught.err


def test_report_rejects_old_inputs(tmp_path):
    k = fake_report.write(tmp_path)
    with pytest.raises(report.Missing, match="measure code"):
        report.prepare(**{**k, "measure_code": "other"})
    with pytest.raises(report.Missing, match="analysis.json not written with today's code"):
        report.prepare(**{**k, "analysis_code": "other"})
    with pytest.raises(report.Missing, match="story.json not written with today's code"):
        report.prepare(**{**k, "story_code": "other"})
    g = fake_report.inputs()
    g["calibration"]["measure_code"] = "other"
    with pytest.raises(report.Missing, match="calibration.json"):
        report.prepare(**fake_report.write(tmp_path / "b", g))
    e = fake_report.inputs()["game"]["runs"]["opt_SS25"]
    (k["cache"] / f"opt_SS25_{e['key'][:20]}").rename(k["cache"] / "deleted")
    with pytest.raises(report.Missing, match="cache: the opt_SS25 "):
        report.prepare(**k)


@pytest.mark.parametrize("name,broken,message", [
    ("p2_opt_SS25", {"parameters": {"case": "old" * 16}}, "case code digest differ"),
    ("cal_rule_a100_AW23", {"code": "old" * 16}, "Initial allocation code digest differ"),
    ("p4_lumoda", {"data": ["lumoda-v4.duckdb", 1, 2]}, "v4 data fingerprint differ"),
    ("oracle_AW24", {"versions": {"numpy": "2.0.0", "pandas": "2.3.3"}}, "library versions differ"),
    ("rule_no_dc_SS25", {"policies": {"markdown": {"parameters": {"code": "old"}}}}, "policy_ablation code"),
], ids=["case", "initial_allocation", "data", "versions", "ablation_code"])
def test_report_rejects_a_run_made_with_old_code(tmp_path, capsys, monkeypatch, name, broken, message):
    """Even with the measure code and the key matching, a run whose `meta.json` was not run with today's code, data
    or versions is `Missing` (a partial rerun cannot bring old runs into the report): stdout empty, exit 1."""
    g = fake_report.inputs()
    e = g["game"]["runs"][name]
    k = fake_report.write(tmp_path, g, metas={name: {**fake_report.meta(e), **broken}})
    with pytest.raises(report.Missing, match=f"cache: the {name} run is old against today's code or data .*{message}"):
        report.prepare(**k)
    real = report.prepare
    monkeypatch.setattr(report, "prepare", lambda small=False, draft=False: real(**k, draft=draft))
    assert report.main([]) == 1
    caught = capsys.readouterr()
    assert caught.out == "" and name in caught.err


def test_report_rejects_a_mismatched_lumoda_key(tmp_path):
    """If an arm's `lumoda_key` is not its path's Lumoda run's or analysis.json was measured from another path 0
    Lumoda (at FULL too), `Missing`."""
    g = fake_report.inputs()
    g["game"]["runs"]["p3_rule_AW24"]["lumoda_key"] = g["game"]["runs"]["lumoda"]["key"]
    with pytest.raises(report.Missing, match="p3_rule_AW24 not measured with its path's current Lumoda run"):
        report.prepare(**fake_report.write(tmp_path / "a", g))
    g = fake_report.inputs()
    g["analysis"]["lumoda_key"] = "other" * 8
    with pytest.raises(report.Missing, match="analysis.json is not from this game.json's path 0 Lumoda"):
        report.prepare(**fake_report.write(tmp_path / "b", g))
    assert report.prepare(**fake_report.write(tmp_path / "c")).valid == {k.name for k in report.grid()}


def test_run_identity_equals_the_meta_fields():
    """`run_identity()` gives the identity fields of a run's meta in the form `simulation.prepare` builds them."""
    from markdown_calendar import policy_ablation, simulation
    k = report.run_identity()
    h = simulation.prepare("lumoda", None, 0, "small", parameters={}, rpt_schedule=None)
    assert {a: report._meta_field({**h.content}, a) for a in report.IDENTITY_FIELDS} == \
        {a: k[a] for a in report.IDENTITY_FIELDS}
    assert k["ablation_code"] == policy_ablation.CODE


def test_report_conservation_when_the_demo_file_is_stale(tmp_path, capsys):
    k = fake_report.write(tmp_path)
    d = scenarios.build(fake_report.inputs()["game"])
    d["results"]["opt|summer"]["summary"]["dead_stock_k"] += 1
    scenarios.write(d, k["demo_path"])
    v = report.prepare(**k)
    assert report.buffered(lambda: report.body(v)) == (1, "")
    assert "DEMO" in capsys.readouterr().err


# --------------------------------------------------------------------------- conditional claims


def test_report_conditional_claims(tmp_path):
    """The narrative sentences depend on the computed value: if the lesson does not hold the report says so plainly
    (spec §6)."""
    g = fake_report.inputs()
    m = _text(tmp_path / "a", g)
    st, p0, el = (_section(m, b) for b in ("STORY", "PATH 0", "ELASTICITY"))
    assert "the lesson is seen at the decision moment (opt marks down before Lumoda)" in st and "NOT SEEN" not in st
    assert "opt never marks this jumpsuit down before the exit" in st
    assert "both rise together" in p0 and "over both seasons better" in p0       # fake: uniform worse than Lumoda
    assert "the plain ε (0.164) is below 1" in el
    g2 = copy.deepcopy(g)
    g2["story"]["lesson"] |= {"many_before_lumoda": False, "many_opt_first_markdown_week": 0, "few_opt_marked_down": True,
                              "few_opt_first_markdown_week": -1}
    g2["story"]["elasticity"]["eps_rows"][0]["dp_rate"] = 0.3
    m2 = _text(tmp_path / "b", g2)
    st2 = _section(m2, "STORY")
    assert "THE LESSON IS NOT SEEN AT THE DECISION MOMENT" in st2 and "the lesson is not seen at the decision moment" in st2
    assert "opt marks this jumpsuit down 1 week before the markdown" in st2
    assert "is below 1" not in _section(m2, "ELASTICITY")


def test_report_question_directions(tmp_path):
    """The direction words come from the computed value: if uniform beats Lumoda QUESTION 1 says "worse"."""
    g = fake_report.inputs()
    for z in ("SS25", "AW24"):
        e = g["game"]["runs"][f"uniform_{z}"]
        e["metrics"]["contribution"] += 1_000_000
        for c, p in zip(e["quartiles"], fake_report.SHARES):
            c["contribution"] += 1_000_000 * p
    for z, t in g["game"]["totals"].items():
        if "uniform" in t:
            t["uniform"]["metrics"]["contribution"] += 2_000_000
    m = _text(tmp_path, g)
    q1 = next(s for s in m.splitlines() if s.startswith("QUESTION 1 · "))
    assert q1.endswith("over both seasons worse")


def test_report_byte_for_byte_the_same(tmp_path):
    assert _text(tmp_path / "a") == _text(tmp_path / "b")


def test_report_paths_summary(tmp_path):
    p = _section(_text(tmp_path), "PATHS")
    assert "5/5 ahead" in p and "path 4: demand seed 20261023" in p


def test_report_data_metrics_definition_and_rule_decomposition(tmp_path):
    """DATA's markdown TRY is printed the same as PATH 0 Lumoda's (R21); the exploration definition is not printed.
    The rule's decomposition (R24) is in DECOMPOSITION and QUESTION 2 answers with it."""
    m = _text(tmp_path)
    da, p0, de = (_section(m, b) for b in ("DATA", "PATH 0", "DECOMPOSITION"))
    g = fake_report.inputs()["game"]["runs"]["lumoda"]["metrics"]["SS25"]
    md = report.s(g["markdown_try"] / 1e6, 2)
    assert f"markdown TRY {md} TRY m (launch → exit" in da and "exploration" not in da and "net of returns" not in da
    assert any(line.startswith("  markdown TRY ") and f"  {md}  " in line for line in p0.splitlines())
    assert "Lumoda → rule_calendar" in de and "the DC (rule − rule_no_dc)" in de
    q2 = next(x for x in m.splitlines() if x.startswith("QUESTION 2 · "))
    assert "the value of starting early (rule − rule_calendar) +0.42 TRY m (+0.4)" in q2      # 2 × (330 − 120) thousand TRY
    assert "the value of seeing the DC (rule − rule_no_dc) +0.58 TRY m (+0.6)" in q2 and "the larger of the two seeing the DC" in q2


def test_dirty_allowance_one_way():
    assert report.within_dirty_allowance(100, 100) and report.within_dirty_allowance(550, 100)
    assert not report.within_dirty_allowance(551, 100) and not report.within_dirty_allowance(99, 100)


def test_report_uses_the_canonical_category_order(tmp_path):
    """The elasticity table lists the categories in the Turkish order of their labels (Elbise & Tulum before Üst
    Giyim): Dresses & Jumpsuits before Tops."""
    el = _section(_text(tmp_path), "ELASTICITY")
    assert el.index("  Dresses & Jumpsuits ") < el.index("  Tops ")
