"""report.py: the English format, buffer + conservation (stdout empty when broken, exit 1), missing or old input,
the section order, the headline gap from the printed values, the row of an arm that cuts nothing (Ruling R13, R20),
the oracle mechanism, the draft without a story (Ruling R-PF3), printing no year. No real data
(`tests/fake_report`); the end-to-end run is by hand (`report.py > output/report.txt`).

Ported from the Turkish `tests/test_rapor.py`; the asserted wording is the English report's.
"""

import re
import statistics
from decimal import Decimal

import pytest

import fake_report
import number_check
import report


def _text(tmp_path, g=None, **extra) -> str:
    v = report.prepare(**fake_report.write(tmp_path, g), **extra)
    code, text = report.buffered(lambda: report.body(v))
    assert code == 0, text
    return text


def _section(text: str, name: str) -> str:
    start = text.index(f"=== {name} ===")
    end = text.find("\n=== ", start + 1)
    return text[start:] if end < 0 else text[start:end]


def _number(text: str) -> Decimal:
    return Decimal(text.replace("−", "-").replace("+", "").replace(",", ""))


_PREPARE = report.prepare


def _main(monkeypatch, k: dict, argv: list[str]) -> int:
    monkeypatch.setattr(report, "prepare", lambda small=False, draft=False: _PREPARE(**k, draft=draft))
    return report.main(argv)


# --------------------------------------------------------------------------- format


def test_english_format():
    assert report.s(1234567.891, 2) == "1,234,567.89" and report.s(824165) == "824,165"
    assert report.s(-3.2, 1) == "−3.2" and report.s(-0.0004, 3) == "0.000" and report.s(None) == "—"
    assert report.s(-632654.98) == "−632,655" and report.s(0.11228, 3) == "0.112"
    assert report.pct(68.97698) == "68.98%" and report.pct(-4.56, 1) == "−4.6%"
    assert report.signed(1.234, 2) == "+1.23" and report.signed(-0.001, 2) == "0.00"
    assert report.mtry_text(report.diff(2983.25, 2975.56, 2)) == "−7.69 TRY m (−7.7)"
    assert report.mtry_text(0.73) == "+0.73 TRY m (+0.7)" and report.mtry_text(0.0) == "0.00 TRY m (0.0)"
    assert report.diff1(37.4949, 38.0251) == 0.5 and report.one_decimal(-0.05) == -0.1
    assert report.years("week 2025 and 1999; a2019b; SS25; AW24; 12,024; 20261021") == ["2025", "1999"]


# --------------------------------------------------------------------------- full report


def test_conservations_hold(tmp_path):
    """Every run of the fake game.json is valid: every section in order, conservation holds, no draft mark."""
    m = _text(tmp_path)
    names = [name for name, _ in report.SECTIONS]
    assert names == ["DISCOVERY", "TRANSFER", "CUTS", "HEADLINE", "ORACLES", "DIAGNOSIS", "DEPTH", "SCENE", "DEMO",
                     "LIMITS", "CONSERVATION"]
    order = [m.index(f"=== {name} ===") for name in names]
    assert order == sorted(order)
    assert "checks held" in _section(m, "CONSERVATION") and report.DRAFT_MARK not in m and "[missing" not in m
    assert len(report.grid()) == 65
    # no year or date is printed (the inputs hold ISO dates), the seasons by quotable names
    assert report.years(m) == [] and "winter season" in m and "summer season" in m
    assert "decision day: 217 days before the first launch" in _section(m, "DISCOVERY")


def test_old_run_refused(tmp_path, capsys, monkeypatch):
    k = fake_report.write(tmp_path / "a")
    with pytest.raises(report.Missing, match="today's measure code"):
        report.prepare(**{**k, "measure_code": "other"})
    with pytest.raises(report.Missing, match="today's decision code"):
        report.prepare(**{**k, "decision_code": "other"})
    with pytest.raises(report.Missing, match="analysis.json not written with today's code"):
        report.prepare(**{**k, "analysis_code": "other"})
    # the key of today's code is another (the code, the data or a version changed): the run is old
    old = lambda spec, c: "x" * 64 if spec.name == "p2_rule_SS25" else fake_report.expected(spec, c)  # noqa: E731
    with pytest.raises(report.Missing, match="p2_rule_SS25: its key is not the key of today's code"):
        report.prepare(**{**k, "key": old})
    old_lum = lambda spec, c: "x" * 64 if spec.name == "p4_lumoda" else fake_report.expected(spec, c)  # noqa: E731
    with pytest.raises(report.Missing, match="p4_lumoda: its key is not the key of today's code"):
        report.prepare(**{**k, "key": old_lum})
    # not in the cache
    k2 = fake_report.write(tmp_path / "b", not_cached=("rule_d20_AW24",))
    with pytest.raises(report.Missing, match="rule_d20_AW24: .*not in the cache"):
        report.prepare(**k2)
    # in the final mode stdout empty, exit 1
    assert _main(monkeypatch, {**k, "measure_code": "other"}, []) == 1
    caught = capsys.readouterr()
    assert caught.out == "" and "today's measure code" in caught.err


@pytest.mark.parametrize("breakage,message", [
    (lambda g: g["game"]["runs"].__setitem__("p5_rule_AW24", dict(g["game"]["runs"]["rule_AW24"])),
     "p5_rule_AW24 is not in today's grid"),
    (lambda g: g["game"]["runs"].pop("p3_model_SS25"), "no p3_model_SS25"),
    (lambda g: [g["game"]["runs"].pop(a) for a in list(g["game"]["runs"]) if a.startswith("p4_")], "no p4_lumoda"),
    (lambda g: g["game"]["runs"]["p1_rule_AW24"].__setitem__("valid", False), "p1_rule_AW24: .*valid False"),
    (lambda g: g["game"]["runs"]["oracle_demand_AW24"]["conservation"].__setitem__("cut_empty", False),
     "oracle_demand_AW24: conservation failed .*cut_empty"),
    (lambda g: g["game"]["runs"]["p2_lumoda"]["seasons"]["SS25"]["conservation"].__setitem__("leftover_balance", False),
     "p2_lumoda: conservation failed \\(SS25\\): leftover_balance"),
    (lambda g: g["game"]["runs"]["p1_rule_SS25"].__setitem__("lumoda_key", "other"), "current Lumoda run"),
    (lambda g: g["decisions"]["rule_SS25"].__setitem__("key", "other"), "the decision record is not game.json's"),
    (lambda g: g["game"].__setitem__("stop", ["rule_AW24: cut no option"]), "stop"),
    (lambda g: g["game"]["paths"].pop("3"), "no game.json paths\\[3\\]"),
    (lambda g: g["game"]["paths"]["1"]["transfer_error"].pop("AW24"), "paths\\[1\\] has no transfer error: AW24"),
    (lambda g: g["analysis"]["lumoda_key"].__setitem__("2", "other"), "analysis.json path 2"),
    (lambda g: g["analysis"]["decision_key"].__setitem__("oracle_demand_AW24", "other"),
     "analysis.json oracle_demand_AW24"),
], ids=["outside_grid", "missing_run", "missing_path", "invalid", "arm_conservation", "lumoda_conservation",
        "lumoda_key", "decision_record", "stop", "path_record", "transfer_error", "analysis_lumoda", "analysis_decision"])
def test_old_or_missing_input_missing(tmp_path, breakage, message):
    g = fake_report.inputs()
    breakage(g)
    with pytest.raises(report.Missing, match=message):
        report.prepare(**fake_report.write(tmp_path, g))


@pytest.mark.parametrize("breakage", [
    lambda g: g["game"]["runs"]["rule_AW24"]["diagnosis"].__setitem__("substituted", 1),
    lambda g: g["game"]["runs"]["p2_rule_SS25"]["contribution"]["game_season"].__setitem__("contribution", 1.0),
    lambda g: g["game"]["runs"]["lumoda"]["seasons"]["AW24"]["contribution"]["other"].__setitem__("contribution", 1.0),
    lambda g: g["game"]["runs"]["p3_rule_d05_AW24"].__setitem__("contribution_gap", -1.0),
    lambda g: g["game"]["cost"]["rule"]["SS25"]["gaps"].__setitem__("4", 5.0),
    lambda g: g["game"]["cost"]["rule"]["total"].__setitem__("median", -1.0),
    lambda g: g["game"]["cost"]["oracle_demand"]["AW24"].__setitem__("paths_ahead", 3),
    lambda g: g["game"]["runs"]["rule_SS25"].__setitem__("cut", ["MDL1"]),
    lambda g: g["game"]["runs"]["p1_model_AW24"]["value_summary"].__setitem__("cut", 2),
    lambda g: g["game"]["runs"]["p1_oracle_share_SS25"].__setitem__("contribution_gap", -1.0),
    lambda g: g["analysis"]["oracles"]["0"]["AW24"]["oracle_demand"].__setitem__("cut", 0),
    lambda g: g["analysis"]["oracles"]["2"]["SS25"]["oracle_demand"].__setitem__("cut_d_below_q", False),
    lambda g: g["analysis"]["transfer"]["SS25"].__setitem__("chain", 0.2),
    lambda g: g["game"]["paths"]["0"]["transfer_error"]["AW24"][3].__setitem__("error", 0.5),
    lambda g: g["analysis"]["discovery"]["SS25"].__setitem__("initial_buy_same", False),
    lambda g: g["analysis"]["discovery"]["AW24"].__setitem__("candidates", 209),
    lambda g: g["game"]["runs"]["oracle_demand_AW24"]["increase"].__setitem__("given_extra_units", 480),
    lambda g: g["game"]["runs"]["p2_model_SS25"]["value_summary"].__setitem__("n", 209),
], ids=["diagnosis_total", "contribution_parts", "lumoda_parts", "contribution_gap", "cost_gap", "cost_median",
        "cost_ahead", "cut_list", "value_cut", "same_run_gap", "analysis_oracle", "oracle_d_below_q",
        "chain_share", "transfer_gap", "initial_buy", "candidates", "increase", "value_candidates"])
def test_broken_total_caught(tmp_path, capsys, breakage):
    g = fake_report.inputs()
    breakage(g)
    v = report.prepare(**fake_report.write(tmp_path, g))
    assert report.buffered(lambda: report.body(v)) == (1, "")
    caught = capsys.readouterr()
    assert caught.out == "" and "conservation broken" in caught.err


def test_main_exit_1_if_a_year_is_printed(tmp_path, capsys, monkeypatch):
    g = fake_report.inputs()
    g["story"]["scene"]["moved"]["name"] = "Jumper 2025"
    g["story"]["candidates"]["AW24"]["rows"][0]["name"] = "Jumper 2025"
    assert _main(monkeypatch, fake_report.write(tmp_path, g), []) == 1
    caught = capsys.readouterr()
    assert caught.out == "" and "the report prints a year (2025)" in caught.err


# --------------------------------------------------------------------------- draft without a story (R-PF3)


def test_no_story_final_missing_draft_exit_2(tmp_path, capsys, monkeypatch):
    """With no story.json the final mode is `Missing` (stdout empty, exit 1); `--draft` skips SCENE and DEMO, the
    other sections whole, the DRAFT list at the end; exit 2 (Ruling R-PF3)."""
    k = fake_report.write(tmp_path, story=False)
    with pytest.raises(report.Missing, match="no story.json"):
        report.prepare(**k)
    assert _main(monkeypatch, k, []) == 1
    assert capsys.readouterr().out == ""
    assert _main(monkeypatch, k, ["--draft"]) == 2
    m = capsys.readouterr().out
    for name in ("SCENE", "DEMO"):
        assert "[missing: story.json" in _section(m, name)
    for name in ("DISCOVERY", "TRANSFER", "CUTS", "HEADLINE", "ORACLES", "DIAGNOSIS", "DEPTH", "LIMITS"):
        assert "[missing" not in _section(m, name), name
    assert f"{report.DRAFT_MARK}: 1 missing or old inputs, 2 sections skipped (SCENE, DEMO" in m
    assert "checks held" in _section(m, "CONSERVATION")


def test_draft_uses_old_records(tmp_path, capsys, monkeypatch):
    """A draft prints the sections with old records (not built with today's decision code) and lists the old
    ones."""
    k = {**fake_report.write(tmp_path), "decision_code": "other"}
    assert _main(monkeypatch, k, ["--draft"]) == 2
    m = capsys.readouterr().out
    assert "HEADLINE · rule − Lumoda · winter season" in m and "not built with today's decision code" in m


# --------------------------------------------------------------------------- headline


_PATH_LINE = re.compile(r"^    path (\d): Lumoda ([\d.,]+) · (\S+(?: \d+%)?) ([\d.,]+) → ([+−]?[\d.,]+) TRY m "
                        r"\(([+−]?[\d.,]+)\)$")
_TOTAL_LINE = re.compile(r"^    path (\d): winter season ([+−]?[\d.,]+) \+ summer season ([+−]?[\d.,]+) = "
                         r"([+−]?[\d.,]+) TRY m")
_MEDIAN = re.compile(r"^  (?:HEADLINE|DEPTH) · (.+) − Lumoda · (.+): path median ([+−]?[\d.,]+) TRY m "
                     r"\(([+−]?[\d.,]+)\); ahead on (\d+)/(\d+) paths$")


def test_gap_from_the_printed_values(tmp_path):
    """The headline gap is the gap of the two printed contributions; the one-decimal value is the two-decimal one
    rounded once; the median and the paths ahead from the printed path gaps; the total's path gap is the sum of
    the two printed season gaps."""
    m = _section(_text(tmp_path), "HEADLINE") + _section(_text(tmp_path / "b"), "DEPTH")
    block, n_path, n_total, n_median = [], 0, 0, 0
    for line in m.splitlines():
        if y := _PATH_LINE.match(line):
            lu, ko, f, f1 = (_number(y.group(i)) for i in (2, 4, 5, 6))
            assert f == ko - lu and Decimal(str(report.one_decimal(float(f)))) == f1
            block.append(f)
            n_path += 1
        elif t := _TOTAL_LINE.match(line):
            assert _number(t.group(2)) + _number(t.group(3)) == _number(t.group(4))
            block.append(_number(t.group(4)))
            n_total += 1
        elif md := _MEDIAN.match(line):
            assert len(block) == int(md.group(6)) == 5
            assert _number(md.group(3)) == Decimal(str(report.rnd(float(statistics.median(block)), 2)))
            assert int(md.group(5)) == sum(x > 0 for x in block)
            block = []
            n_median += 1
    assert n_path == (4 + 3) * 2 * 5 and n_total == (4 + 3) * 5 and n_median == (4 + 3) * 3


def test_headline_lines(tmp_path):
    """Spec §5's headline (model − lumoda) is printed with the path median, beside it the row of the model cutting
    nothing (R13, R20); rule, oracle_demand, oracle_share − lumoda the same way. Path 0 is not the headline."""
    m = _section(_text(tmp_path), "HEADLINE")
    for arm in report.ARMS:
        name = report.arm_name(arm)
        for z in ("winter season", "summer season", "both seasons"):
            assert len(re.findall(rf"^  HEADLINE · {name} − Lumoda · {z}: path median ", m, re.M)) == 1, (arm, z)
    for arm in ("model", "oracle_share"):
        assert (f"HEADLINE · on all 5 paths and in both seasons, of 210 options {arm} cut 0: the arm is Lumoda itself "
                f"(its run key is Lumoda's), {arm} − Lumoda = 0 by definition.") in m
    assert "HEADLINE · model − Lumoda · both seasons: path median 0.00 TRY m (0.0); ahead on 0/5 paths" in m
    assert "oracle_demand · winter season: options cut (path 0 · 1 · 2 · 3 · 4) 1 · 0 · 0 · 0 · 0" in m
    assert "HEADLINE · oracle_demand − Lumoda · winter season: path median 0.00 TRY m (0.0); ahead on 1/5 paths" in m
    # rule: path 0 −7.69; the path median is path 2's gap (−7.69 + 2 × 0.15 = −7.38), not path 0
    assert "    path 0: Lumoda 2,983.25 · rule 2,975.56 → −7.69 TRY m (−7.7)" in m
    assert "HEADLINE · rule − Lumoda · winter season: path median −7.38 TRY m (−7.4); ahead on 0/5 paths" in m


def test_oracle_mechanism(tmp_path):
    k = _section(_text(tmp_path), "ORACLES")
    assert "net = m·S − a·(q − S) − p·m·S" in k and "only an option with D < q can be cut" in k
    assert ("ORACLE · winter season: options whose true demand exceeds the plan (D > q) on path 0: 175/210, "
            "ΣD 2,650,000 ÷ Σq 1,532,340 = 1.73") in k
    assert "ORACLE · summer season: options whose true demand exceeds the plan (D > q) on path 0: 182/210" in k
    assert "path median 173/210" in k
    assert ("oracle_demand's lowest net, path 0: −632,655 TRY (1 options with net < 0, 1 options cut)") in k


def test_transfer_diagnosis_discovery(tmp_path):
    m = _text(tmp_path)
    g = _section(m, "TRANSFER")
    assert "Shirt" in g and "chain share (the pool of every event, 5,209 events) 0.112" in g
    assert "the true share's mean weighted by unmet demand 0.298" in g and "placebo" in g
    assert "−0.002" in g and "+0.006" in g
    t = _section(m, "DIAGNOSIS")
    assert "extra initial buy (Ruling R3): for 8 options 470 units requested, 470 given" in t
    assert "rule · winter season · path 0: 21 options cut" in t
    k = _section(m, "DISCOVERY")
    assert "options the MOQ binds 0" in k and "their options 46/210" in k
    s = _section(m, "LIMITS")
    for part in ("Ruling R17", "Ruling R16", "sales above the plan", "the leftover risk of the extra units",
                 "the cost of complexity", "estimate comes out low"):
        assert part in s


# --------------------------------------------------------------------------- number check


def test_number_check_wired(tmp_path):
    assert number_check.ARTICLES.parts[-3:] == ("article", "collection", "sku-rationalisation")
    assert number_check.REPORT == report.ROOT / "output" / "report.txt"
    draft = tmp_path / "report.txt"
    draft.write_text("DRAFT: 1 missing", encoding="utf-8")
    assert number_check.main(["--english", "--report", str(draft)]) == 2
    assert number_check.main(["--english", f"--report={draft}"]) == 2
    tr_draft = tmp_path / "rapor.txt"
    tr_draft.write_text("TASLAK: 1 eksik", encoding="utf-8")
    assert number_check.main(["--report", str(tr_draft)]) == 2


def test_draft_without_analysis_prints_game_json_sections(tmp_path, capsys, monkeypatch):
    """With no analysis.json the draft prints the lines resting on game.json (the TRANSFER table, the oracles' cuts
    and nets) and passes the ones resting on the analysis as "[missing: …]"."""
    g = fake_report.inputs()
    g["analysis"] = None
    assert _main(monkeypatch, fake_report.write(tmp_path, g), ["--draft"]) == 2
    m = capsys.readouterr().out
    assert "[missing: analysis.json" in _section(m, "DISCOVERY")
    tr = _section(m, "TRANSFER")
    assert "Shirt" in tr and "[missing: analysis.json transfer winter season" not in tr \
        and "[missing: analysis.json transfer AW24]" in tr
    k = _section(m, "ORACLES")
    assert "−632,655" in k and "[missing: analysis.json oracles AW24]" in k
    assert "checks held" in _section(m, "CONSERVATION")


# --------------------------------------------------------------------------- review 1 fixes


_ORACLE_ROW = re.compile(r"^  (\d)\s+(\d+)/210\s+(\d+)\s+([\d,]+)\s+([\d,]+)\s+([\d.]+)\s", re.M)


def test_oracles_print_the_operands(tmp_path):
    """ΣD and Σq are printed; the ratio from the two printed integers (Review 1, Important 1)."""
    k = _section(_text(tmp_path), "ORACLES")
    rows = _ORACLE_ROW.findall(k)
    assert len(rows) == 2 * 5
    for _, _, _, td, tq, r in rows:
        assert Decimal(str(report.rnd(report.ratio(int(_number(td)), int(_number(tq))), 2))) == _number(r)
    assert "  0     175/210  34     2,650,000  1,532,340  1.73" in k


def test_transfer_claim_bound_to_the_measurement(tmp_path, capsys, monkeypatch):
    """LIMITS' "the estimate is low" line is printed with its basis; if the measurement does not hold the final
    mode is `Missing`, the draft does not print the line (Review 1, Important 2)."""
    m = _text(tmp_path)
    assert "is the estimate low (the basis of LIMITS): yes" in _section(m, "TRANSFER")
    s = _section(m, "LIMITS")
    assert "estimate comes out low" in s and "Measurement: winter season: the lowest of the 5 measured paths is path" in s
    assert ("on path 0 the weighted mean estimate 0.110 and the chain share 0.112, the truth's weighted mean "
            "0.298") in s

    def reverse(g):                                # in path 3's summer season the estimate above the truth
        for r in g["game"]["paths"]["3"]["transfer_error"]["SS25"]:
            r["estimate"] = r["truth"] + 0.05
            r["error"] = 0.05
        return g

    for i, breakage in enumerate([reverse, lambda g: g["analysis"]["transfer"]["AW24"].__setitem__("estimate", 0.4) or g]):
        k = fake_report.write(tmp_path / f"t{i}", breakage(fake_report.inputs()))
        assert _main(monkeypatch, k, []) == 1
        y = capsys.readouterr()
        assert y.out == "" and "the estimate is low' does not hold in the measurement" in y.err
        assert _main(monkeypatch, k, ["--draft"]) == 2
        m = capsys.readouterr().out
        assert "estimate comes out low" not in _section(m, "LIMITS")
        assert "does not hold in the measurement, not printed" in _section(m, "LIMITS")
        assert "the basis of LIMITS): NO" in _section(m, "TRANSFER")


def test_printed_constants_from_the_code(tmp_path, monkeypatch):
    """TRANSFER's window days and event threshold, DISCOVERY's fill threshold are printed from the constants
    (Review 1, M1)."""
    monkeypatch.setattr(report.source, "HISTORY_DAYS", 400)
    monkeypatch.setattr(report.constants, "TRANSFER_MIN_EVENTS", 250)
    monkeypatch.setattr(report.analysis, "FULL_THRESHOLD", 0.98)
    m = _text(tmp_path)
    assert "of the 400 days before the decision day" in m and "(≥ 250 events)" in m and "a use ≥ 98%" in m


def test_ahead_count_same_as_raw_gap(tmp_path, capsys, monkeypatch):
    """A path with a raw gap of (0, 5,000 TRY) is not counted "ahead" at a printed 0.00: if the printed ahead count
    parts from the one counted from the raw gaps the final mode is `Missing`, the draft prints a warning (Review 1,
    M2)."""
    g = fake_report.inputs()
    runs = g["game"]["runs"]
    e = runs["p4_rule_SS25"]
    lk = runs["p4_lumoda"]["seasons"]["SS25"]["contribution"]["contribution"]
    e["contribution"] = fake_report._contribution(lk + 3_000.0)
    e["contribution_gap"] = e["contribution"]["contribution"] - lk
    e["diagnosis"]["leftover_cost"] = e["contribution"]["leftover_cost"]
    g["game"]["cost"] = report.game.cost_table(runs)
    k = fake_report.write(tmp_path, g)
    assert _main(monkeypatch, k, []) == 1
    y = capsys.readouterr()
    assert y.out == "" and "the printed paths ahead 0 ≠ 1 from the raw gaps" in y.err
    assert _main(monkeypatch, k, ["--draft"]) == 2
    assert "[warning: HEADLINE rule SS25: the printed paths ahead 0 ≠ 1 from the raw gaps" in capsys.readouterr().out


def test_no_increase_final_missing(tmp_path, capsys, monkeypatch):
    """If a cutting run has no `increase` the final mode is `Missing`; a draft prints "—" (Review 1, M3)."""
    g = fake_report.inputs()
    g["game"]["runs"]["rule_AW24"].pop("increase")
    k = fake_report.write(tmp_path, g)
    assert _main(monkeypatch, k, []) == 1
    y = capsys.readouterr()
    assert y.out == "" and "rule_AW24 has no increase" in y.err
    assert _main(monkeypatch, k, ["--draft"]) == 2
    assert "extra initial buy (Ruling R3): for — options — units requested" in _section(capsys.readouterr().out,
                                                                                        "DIAGNOSIS")


def test_final_mode_missing_field_missing_message(tmp_path, capsys, monkeypatch):
    """In the final mode a section's KeyError/TypeError is `Missing`, not a traceback (stdout empty, exit 1;
    Review 1, M5)."""
    g = fake_report.inputs()
    g["game"]["runs"]["rule_AW24"]["diagnosis"].pop("moq_excess")
    assert _main(monkeypatch, fake_report.write(tmp_path, g), []) == 1
    y = capsys.readouterr()
    assert y.out == "" and "Missing" in y.err and ("CUTS" in y.err or "DIAGNOSIS" in y.err)
    assert "moq_excess" in y.err


def test_story_lumoda_key_required(tmp_path):
    """story.json must carry `lumoda_key` and it must be path 0 Lumoda's (Ruling R21)."""
    for i, (value, message) in enumerate(((None, "story.json has no lumoda_key"),
                                          ("other", "not from this game.json's path 0 Lumoda run"))):
        g = fake_report.inputs()
        if value is None:
            g["story"].pop("lumoda_key")
        else:
            g["story"]["lumoda_key"] = value
        with pytest.raises(report.Missing, match=message):
            report.prepare(**fake_report.write(tmp_path / str(i), g))
