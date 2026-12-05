"""report.py: the English number format, single rounding, buffer + conservation (broken: stdout empty, exit 1),
missing or stale inputs, the section order (spec §5), the headline questions, the conditional claims. No real
data (`tests/fake_report`); the end-to-end run by hand (`report.py > output\\report.txt`)."""

import copy
import re

import pytest

import analysis
import report
import scenarios
from tests import fake_report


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
    assert report.pct(68.97698, 2) == "68.98%" and report.y(0.1234) == "12.3%" and report.pct(-4.56) == "−4.6%"
    assert report.signed(1.234, 2) == "+1.23" and report.signed(-0.001, 2) == "0.00"
    assert report.try_(116405702.4) == "TRY 116,405,702 (TRY 116.4 million)"


def test_single_rounding():
    """A one-decimal difference is the two-decimal difference rounded once, not the difference of one-decimal
    levels; the demo and the report round by the same rule."""
    for x2, x1 in ((0.95, 1.0), (-0.35, -0.4), (0.25, 0.3), (1.45, 1.5), (0.02, 0.0)):
        assert report.one_decimal(x2) == pytest.approx(x1)
    a, c = 40.04, 40.15                                   # two decimals: +0.11 → +0.1; one-decimal levels 40.0 / 40.2
    assert report.diff(a, c, 2) == pytest.approx(0.11) and report.diff1(a, c) == pytest.approx(0.1)
    assert report.diff(a, c, 1) == pytest.approx(0.2)
    assert report.fmt_diff("size_loss_share", a, c) == "+0.11 pts (+0.1)"
    for x in (10.045, 94.2449, 37.205, 0.65):
        assert scenarios.round_value(x, 1) == report.one_decimal(report.shown(x, 2))
    assert scenarios.round_value(10.045, 1) == pytest.approx(10.1)       # one decimal directly would give 10.0
    assert scenarios.round_value(1234.5, 0) == 1235


def test_report_differences_from_printed_values(tmp_path):
    """ARMS' difference line prints the two-decimal difference and it rounded once (in the fake data the first-4-
    weeks size loss P1 − Lumoda = 38.84 − 40.04 = −1.20 → −1.2)."""
    m = _section(_text(tmp_path), "ARMS")
    assert "first 4 wk size loss −1.20 pts (−1.2)" in m
    for two, one in re.findall(r"([+−]\d+\.\d\d) pts \(([+−]?\d+\.\d)\)", m):
        x2 = float(two.replace("−", "-"))
        assert report.s(report.one_decimal(x2), 1) == one.lstrip("+")


def test_report_same_goods_12_14_approximate(tmp_path):
    """ARMS' goods table prints 'yes' only for the 7-unit arms; the 12- and 14-unit arms 'approx. (±N units)' (the
    conversion difference); ABLATION prints the moves at cell level; R16 is not 'under review'."""
    m = _text(tmp_path)
    goods = _section(m, "ARMS").split("goods and clipping")[1]
    row = {name: line for line in goods.splitlines() for name in report.ARM_NAMES.values()
           if line.startswith(f"  {name}  ")}
    assert "yes" in row["P1 single 7-unit"] and "approx. (+12 units)" in row["P3 three 12-unit"]
    assert "approx. (−7 units)" in row["P1 14-unit 2-2-4-4-2"] and "yes" not in row["P1 14-unit 2-2-4-4-2"]
    ab = _section(m, "ABLATION")
    assert "12-unit arms (same conversion): units differ in 4/8 cells, Σ|diff| 20 units, net +12 units" in ab
    assert "P1 14-unit: units differ in 4/8 cells, Σ|diff| 20 units, net −7 units" in ab
    assert "under review" not in m


# --------------------------------------------------------------------------- buffer, conservation, missing


def test_report_full_and_section_order(tmp_path):
    m = _text(tmp_path)
    order = [m.index(f"=== {name} ===") for name, _ in report.SECTIONS]
    assert order == sorted(order) and [name for name, _ in report.SECTIONS] == [
        "DATA", "PACK", "CURVE", "DESIGN", "ARMS", "PATHS", "K CURVE", "ABLATION", "CLUSTERING CROSSTAB", "STORY",
        "DEMO", "NARRATIVE ASSUMPTIONS", "CONSERVATION"]
    where = {1: "PACK", 2: "CURVE", 3: "CLUSTERING CROSSTAB", 4: "K CURVE", 5: "K CURVE", 6: "ABLATION"}
    for n, section in where.items():
        assert m.count(f"QUESTION {n} · ") == 1 and f"QUESTION {n} · " in _section(m, section)
    assert "checks held" in _section(m, "CONSERVATION") and "DRAFT" not in m
    assert "dc:" in _section(m, "NARRATIVE ASSUMPTIONS") and "R16" in _section(m, "NARRATIVE ASSUMPTIONS")


@pytest.mark.parametrize("breaker", [
    lambda g: g["game"]["runs"]["p1"]["metrics"].__setitem__("clipped_units", 7.0),
    lambda g: g["game"]["runs"]["validation"]["initial_allocation"].__setitem__("matching", 50),
    lambda g: g["game"]["runs"]["path2_p2"]["conservation"].__setitem__("diff_units", 3),
    lambda g: g["game"]["runs"]["p2"]["metrics"].__setitem__("initial_allocation_units", 6_993.0),
    lambda g: g["analysis"]["initial_allocation"]["3"].__setitem__("key_same", False),
    lambda g: g["analysis"]["design"]["p2"]["assignment"].__setitem__("S4", "1-1-2-2-1"),
    lambda g: g["story"]["small"].__setitem__("pattern", "1-1-2-2-1"),
    lambda g: g["game"]["runs"]["path4_p3_12"]["conservation"].__setitem__("net_diff_units", 11),
    lambda g: g["game"]["runs"]["p1_14"]["conversion"].__setitem__("option_max_diff", 14),
    lambda g: g["game"]["runs"]["path4_p3_12"]["metrics"].__setitem__("clipped_units", 12.0),
], ids=["clipping", "validation", "same_goods_pair", "initial_allocation", "initial_allocation_key", "design_record",
        "story_pack", "conversion_conservation_12", "option_limit_14", "clipping_12"])
def test_report_empty_when_conservation_breaks(tmp_path, capsys, breaker):
    g = fake_report.inputs()
    breaker(g)
    v = report.prepare(**fake_report.write(tmp_path, g))
    assert report.buffered(lambda: report.body(v)) == (1, "")
    caught = capsys.readouterr()
    assert caught.out == "" and "conservation broken" in caught.err


def test_report_main_missing_run_empty_and_exit_1(tmp_path, capsys, monkeypatch):
    """If a grid run is missing (or not measured with today's measure code, or without its cache folder) the strict
    mode is `Missing`: stdout empty, exit 1; a draft skips the section and lists what is missing (exit 2)."""
    g = fake_report.inputs()
    del g["game"]["runs"]["path3_p1"]
    k = fake_report.write(tmp_path, g)
    with pytest.raises(report.Missing, match="path3_p1"):
        report.prepare(**k)
    original = report.prepare
    monkeypatch.setattr(report, "prepare", lambda small=False, draft=False: original(**k, draft=draft))
    assert report.main([]) == 1
    caught = capsys.readouterr()
    assert caught.out == "" and "path3_p1" in caught.err
    assert report.main(["--draft"]) == 2
    out = capsys.readouterr().out
    assert "[missing: run path3_p1]" in out and "DRAFT" in out and "=== CONSERVATION ===" in out


def test_report_rejects_stale_inputs(tmp_path):
    k = fake_report.write(tmp_path)
    with pytest.raises(report.Missing, match="measure code"):
        report.prepare(**{**k, "measure_code": "other"})
    with pytest.raises(report.Missing, match="analysis.json not written with today's code"):
        report.prepare(**{**k, "analysis_code": "other"})
    with pytest.raises(report.Missing, match="story.json not written with today's code"):
        report.prepare(**{**k, "story_code": "other"})
    (k["cache"] / "p2_p2__________________").rename(k["cache"] / "deleted")
    with pytest.raises(report.Missing, match="cache: p2 "):
        report.prepare(**k)


def test_report_conservation_when_demo_file_stale(tmp_path, capsys):
    k = fake_report.write(tmp_path)
    d = scenarios.build_content(*(lambda g: (g["game"], g["analysis"]))(fake_report.inputs()))
    d["results"]["1|7"]["summary"]["gross_profit_try"] += 1
    scenarios.write(d, k["demo_path"])
    v = report.prepare(**k)
    assert report.buffered(lambda: report.body(v)) == (1, "")
    assert "DEMO" in capsys.readouterr().err


# --------------------------------------------------------------------------- conditional claims


def test_report_conditional_claims(tmp_path, monkeypatch):
    """The narrative sentences hang on the computed value: if the value does not hold the sentence is not printed."""
    g = fake_report.inputs()
    m = _text(tmp_path / "a", g)
    kc, cv, ab, cl = (_section(m, b) for b in ("K CURVE", "CURVE", "ABLATION", "CLUSTERING CROSSTAB"))
    assert "the gain saturates at K = 2" in kc and "(saturation at K = 2)" in kc
    assert "in the 12-unit pack K = 4 and store-specific give the same patterns and assignment as K = 3" in kc
    assert "the top of the grid" in cv and "by a hair" in cv and "shrinkage does not change the result" in cv
    assert "the measure without the referee chooses the pool line, the measure with the referee the Collection line" in cv
    assert "the censoring correction does not change the 7-unit design" in ab
    assert "has no 12-unit counterpart" in ab and "pack size alone (same content): P1 14-unit − P1" in ab
    assert re.search(r"P3 12-unit − P1 12-unit: first 4 wk avail\. [+−]\d+\.\d\d pts \([+−]?\d+\.\d\)", ab)
    assert "the two axes are independent" not in cl and "(independent)" not in cl     # the fake clusters follow the profile
    assert "the oracle changes the assignment only at this store: S3" in kc
    assert "the DC definition does not change the design in this data" in _section(m, "DESIGN")
    assert "the best single pack is not Lumoda's" in _section(m, "PACK")
    assert "in a 7-unit pack 1/7 = 14.3%, in a 12-unit pack 1/12 = 8.3%" in _section(m, "PACK")
    assert scenarios.TARGET.name == "size-and-pack.json"

    g2 = copy.deepcopy(g)
    g2["analysis"]["curve"]["kappa"] = 1600.0
    g2["analysis"]["curve"]["kappa_table"][1]["l1"] = 0.0270
    g2["analysis"]["curve"]["new_choice"]["l1_chain"] = 0.19
    g2["analysis"]["curve"]["l1"]["shrunk"] = 0.0300
    g2["analysis"]["dc"]["design_same"]["p2"]["both_definitions"] = False
    monkeypatch.setattr(report, "INDEPENDENT_ARI", 0.3)          # the fake ARI −0.286: under the threshold
    g2["analysis"]["oracle"] |= {"same_assignment": True, "differing_stores": [], "differing": {}}
    m2 = _text(tmp_path / "b", g2)
    kc2, cv2, cl2 = (_section(m2, b) for b in ("K CURVE", "CURVE", "CLUSTERING CROSSTAB"))
    assert "the top of the grid" not in cv2 and "by a hair" not in cv2 and "shrinkage does not change the result" not in cv2
    assert "the DC definition does not change the design in this data" not in _section(m2, "DESIGN")
    assert "the two axes are independent" in cl2 and "(independent)" in cl2
    assert "the oracle does not change the assignment" in kc2
    assert "was added after the results were seen" in _section(m2, "STORY")
    assert "first_condition" in _section(m2, "NARRATIVE ASSUMPTIONS")
    assert "the unchosen chain would give" not in cv2                   # no unreadable store in the fake data


def test_report_saturation_and_dead_choice(tmp_path, capsys):
    """If 7-unit K = 3 has no twin, the saturation sentence is not printed, K = 3 shows as "not run" and the demo
    combination 3|7 has no result: a dead choice in the interface breaks conservation."""
    g = fake_report.inputs()
    for r in g["analysis"]["k_curve"]:
        if r["units"] == 7 and r["K"] == 3:
            r["same"] = None
    v = report.prepare(**fake_report.write(tmp_path, g))
    ek = []
    report.k_curve_section(v, ek)
    report.demo_section(v, ek)
    out = capsys.readouterr().out
    assert "saturat" not in out and re.search(r"K = 3 +not run", out)
    assert re.search(r"combinations missing from the file.*3\|7", out)
    assert ("DEMO: every combination of the interface has a result", False) in ek
    assert report.buffered(lambda: report.body(v)) == (1, "")


def test_report_new_store_with_the_unchosen_curve(tmp_path):
    """The referee's verdict on an unreadable store is against the curve the rule did not choose (the static profile
    if the chain was chosen)."""
    g = fake_report.inputs()
    g["analysis"]["curve"]["new"] = {
        "S9": {"source": "chain", "n": 0.0, "static_profile": "large", "profile": "medium", "shift": -1, "l1_final": 0.24,
               "l1_chain": 0.24, "l1_static_profile": 0.43}}
    cv = _section(_text(tmp_path / "a", g), "CURVE")
    assert "the unchosen static profile would give 0.4300 (by the referee the choice is good)" in cv
    g["analysis"]["curve"]["new"]["S9"] |= {"source": "profile", "l1_final": 0.43}
    cv = _section(_text(tmp_path / "b", g), "CURVE")
    assert "the unchosen chain would give 0.2400 (by the referee the choice is poor)" in cv


def test_report_byte_for_byte_the_same(tmp_path):
    assert _text(tmp_path / "a") == _text(tmp_path / "b")


def test_report_profile_rows_in_the_turkish_order(tmp_path):
    """The clustering crosstab's profile rows follow the Turkish order (buyuk, kucuk, orta → large, small, medium),
    not the English text order."""
    cl = _section(_text(tmp_path), "CLUSTERING CROSSTAB")
    rows = [line.split()[0] for line in cl.splitlines() if line.startswith("  ") and line.split()[0] in
            ("large", "small", "medium")]
    assert rows == ["large", "small", "medium"]


def test_report_line_group_tie_breaks_in_the_turkish_order(tmp_path):
    """A tie between line groups breaks by the Turkish name order (Basic+NOS, Collection, havuz → pool)."""
    g = fake_report.inputs()
    for r in g["analysis"]["curve"]["line"].values():
        r["unrefereed_corrected"] = 0.0279
    cv = _section(_text(tmp_path, g), "CURVE")
    assert "the measure without the referee chooses the Basic+NOS line" in cv


def test_analysis_code_digest_outside_the_story():
    """The analysis code digest covers the package's modules outside the story and analysis.py."""
    assert len(analysis.code_digest()) == 64 and analysis.code_digest() == analysis.code_digest()


@pytest.mark.data
def test_analysis_does_not_run_without_the_cache(tmp_path):
    """analysis.py runs nothing: if path 0's validation run is not in the cache it gives `Missing` and starts no
    simulation. (It builds the SMALL world for the run key: marked `data` for the memory budget.)"""
    from size_and_pack import game as game_module
    setup = game_module.Setup(scale="small", cache=tmp_path / "runs", output=tmp_path, progress=False)
    with pytest.raises(analysis.Missing, match="is not in the cache"):
        analysis.build(setup)
    assert not (tmp_path / "runs").exists() or not any((tmp_path / "runs").iterdir())
